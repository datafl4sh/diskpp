/*
 * DISK++, a template library for DIscontinuous SKeletal methods.
 *
 * Matteo Cicuttin (C) 2026
 * matteo.cicuttin@polito.it
 *
 * Politecnico di Torino - DISMA
 * Dipartimento di Matematica
 */

#include <iostream>
#include <optional>

#include <getopt.h>

#include "diskpp/mesh/mesh.hpp"
#include "diskpp/mesh/meshgen.hpp"
#include "diskpp/mesh/mesh_dual.hpp"
#include "diskpp/quadratures/quadratures.hpp"
#include "diskpp/solvers/direct_solvers.hpp"
#include "diskpp/solvers/eigensolvers.hpp"
#include "diskpp/output/silo.hpp"
#include "diskpp/methods/hho_slapl.hpp"
#include "diskpp/loaders/loader.hpp"
#include "sgr/sgr.hpp"

#include "sol/sol.hpp"

#include "bm.hpp"

template<typename Mesh>
struct source;

template<disk::mesh_2D Mesh>
struct source<Mesh> {
    using point_type = typename Mesh::point_type;
    auto operator()(const point_type& pt) const {
        auto sx = std::sin(M_PI*pt.x());
        auto sy = std::sin(M_PI*pt.y());
        return 2.0*M_PI*M_PI*sx*sy;
    }
};

template<typename Mesh>
struct solution;

template<disk::mesh_2D Mesh>
struct solution<Mesh> {
    using point_type = typename Mesh::point_type;
    auto operator()(const point_type& pt) const {
        auto sx = std::sin(M_PI*pt.x());
        auto sy = std::sin(M_PI*pt.y());
        return sx*sy;
    }
};

int main(int argc, char **argv)
{
    bool shake_mesh = false;
    double divisor = 10.0;
    size_t level = 1;
    std::optional<unsigned int> seed;
    const char *mesh_filename = nullptr;
    bool use_dual = false;

    int ch;
    while ( (ch = getopt(argc, argv, "Dd:g:l:r:s")) != -1 )
    {
        switch(ch)
        {       
            case 'd':
                divisor = std::abs(std::stod(optarg));
                break;

            case 'l':
                level = std::stoull(optarg);
                break;

            case 'r':
                seed = std::stoi(optarg);
                break;

            case 's':
                shake_mesh = true;
                break;

            case 'D':
                use_dual = true;
                break;

            case 'g':
                mesh_filename = optarg;
                break;

            case '?':
            default:
                std::cout << "Invalid option" << std::endl;
                return 1;
        }
    }
    
    using T = double;
    using mesh_type = disk::generic_mesh<T,2>;
    using point_type = typename mesh_type::point_type;
    using bmcd = disk::bm_cell_data<mesh_type>;
    using bmbasis = typename bmcd::basis_type;
    using bmgradient = typename bmcd::gradient_type;
    using plotmesh_type = disk::simplicial_mesh<T, 2>;

    mesh_type msh;
    
    if (not mesh_filename) {
        auto mesher = disk::make_fvca5_hex_mesher(msh);
        mesher.make_level(level);
    } else {
        if (use_dual) {
            disk::triangular_mesh<T> pmsh;
            disk::gmsh_geometry_loader<disk::triangular_mesh<T>> loader;
            loader.read_mesh(mesh_filename);
            loader.populate_mesh(pmsh);
            msh = compute_dual(pmsh);
        } else {
            disk::gmsh_geometry_loader<mesh_type> loader;
            loader.read_mesh(mesh_filename);
            loader.populate_mesh(msh);
        }
    }

    auto avgh = disk::average_diameter(msh);

    if (shake_mesh) {
        disk::shake(msh, avgh/divisor, seed);
    }
    
    source<mesh_type> f;

    disk::silo_database silo;
    silo.create("bm_poisson.silo");
    silo.add_mesh(msh, "mesh");

    disk::hho::slapl::degree_info di(0);
    auto assm = disk::hho::slapl::make_assembler(msh, di);

    std::vector<bmcd> local_cell_data;

    for (size_t i = 0; i < msh.cells_size(); i++) {
        const auto& cl = msh.cell_at(i);
        auto bar = barycenter(msh, cl);
        auto pts = points(msh, cl);

        local_cell_data.emplace_back(msh, cl);
        const bmcd& cdata = local_cell_data.back();
        auto Ne = cdata.complex_vertices.size(); 
        disk::dynamic_matrix<T> lhs = disk::dynamic_matrix<T>::Zero(Ne, Ne);
        disk::dynamic_vector<T> rhs = disk::dynamic_vector<T>::Zero(Ne);

        auto qps = integrate(msh, cl, 2*Ne);
        for (auto& qp : qps) {
            auto [B1, gB1] = cdata.eval_bases(qp.point());
            lhs += qp.weight() * gB1 * gB1.transpose();
            rhs += qp.weight() * f(qp.point()) * B1;
        }

        assm.assemble(msh, cl, lhs, rhs);
    }
    assm.finalize();


    disk::dynamic_vector<T> sol;
    disk::solvers::sparse_lu(assm.LHS, assm.RHS, sol);

    std::vector<T> u_data;
    std::vector<T> pvtx;
    std::vector<T> area;

    Eigen::Matrix<T, Eigen::Dynamic, 2> vecs;
    vecs.resize(msh.cells_size(), 2);

    T L2err = 0.0;
    auto u = solution<mesh_type>();

    for (size_t i = 0; i < msh.cells_size(); i++) {
        auto cl = msh.cell_at(i);
        const bmcd& cdata = local_cell_data[i];
        auto Ne = cdata.complex_vertices.size(); 

        auto [B1, gB1] = cdata.eval_bases(barycenter(msh, cl));
    
        auto locsol = assm.take_local_solution(msh, cl, sol);
        u_data.push_back( locsol.dot(B1) );

        auto qps = integrate(msh, cl, 2*Ne);
        for (auto& qp : qps) {
            auto [B2, gB2] = cdata.eval_bases(qp.point());
            auto uh = locsol.dot(B2);
            L2err += qp.weight() * (uh - u(qp.point())) * (uh - u(qp.point()));
        }

        pvtx.push_back( cdata.pivot_idx );
        auto pts = points(msh, cl);
        disk::static_vector<T,2> v = (pts[cdata.pivot_idx] - barycenter(msh, cl)).to_vector();
        vecs.row(i) = v;
        area.push_back( disk::signed_shoelace(msh, cl) );
    }

    silo.add_variable("mesh", "u", u_data, disk::zonal_variable_t);
    silo.add_variable("mesh", "pvtx", pvtx, disk::zonal_variable_t);
    silo.add_variable("mesh", "ptrs", vecs, disk::zonal_variable_t);
    silo.add_variable("mesh", "area", area, disk::zonal_variable_t);

    plotmesh_type pltmsh;
    disk::submesh_via_gmsh(msh, pltmsh, 0.1);
    silo.add_mesh(pltmsh, "plotmesh");

    std::vector<T> u_fine;
    u_fine.resize(pltmsh.points_size());

    for (auto& pcl : pltmsh) {
        auto di = pltmsh.domain_info(pcl);
        auto id = di.id();

        const auto& cl = msh.cell_at(id);
        auto clofs = offset(msh, cl);

        const bmcd& cdata = local_cell_data[clofs];

        auto ptids = pcl.point_ids();
        for (size_t i = 0; i < ptids.size(); i++) {
            auto pt = pltmsh.point_at(ptids[i]);
            auto [B1, gB1] = cdata.eval_bases(pt);
            auto locsol = assm.take_local_solution(msh, cl, sol);
            u_fine[ ptids[i] ] = locsol.dot(B1);
        }
    }

    silo.add_variable("plotmesh", "u_fine", u_fine, disk::nodal_variable_t);

    std::cout << "h = " << disk::average_diameter(msh) << ", ";
    std::cout << "L2 error = " << std::sqrt(L2err) << std::endl;

    return 0;
}