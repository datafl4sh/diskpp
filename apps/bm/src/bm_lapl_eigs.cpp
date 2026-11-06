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

#include "bm.hpp"


int main(int argc, char **argv)
{
    bool shake_mesh = false;
    double divisor = 10.0;
    size_t level = 1;
    std::optional<unsigned int> seed;

    double min_eigval = 1;
    double max_eigval = 100;
    size_t subspace_size = 20;
    const char *mesh_filename = nullptr;
    bool use_dual = false;

    int ch;
    while ( (ch = getopt(argc, argv, "Dd:l:r:sm:M:S:g:")) != -1 )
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

            case 'm':
                min_eigval = std::stod(optarg);
                break;

            case 'M':
                max_eigval = std::stod(optarg);
                break;

            case 'S':
                subspace_size = std::stoull(optarg);
                break;

            case 'g':
                mesh_filename = optarg;
                break;

            case 'D':
                use_dual = true;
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

    mesh_type msh;

    if (not mesh_filename) {
        auto mesher = disk::make_fvca5_hex_mesher(msh);
        mesher.make_level(level);
        auto avgh = disk::average_diameter(msh);

        if (shake_mesh) {
            disk::shake(msh, avgh/divisor, seed);
        }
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

    disk::silo_database silo;
    silo.create("bm_lapl_eigs.silo");
    silo.add_mesh(msh, "mesh");

    disk::hho::slapl::degree_info di(0);
    auto assmK = disk::hho::slapl::make_assembler(msh, di);
    auto assmM = disk::hho::slapl::make_assembler(msh, di);

    std::vector<bmcd> local_cell_data;

    for (size_t i = 0; i < msh.cells_size(); i++) {
        const auto& cl = msh.cell_at(i);
        auto bar = barycenter(msh, cl);
        auto pts = points(msh, cl);

        local_cell_data.emplace_back(msh, cl);
        const bmcd& cdata = local_cell_data.back();
        auto Ne = cdata.complex_vertices.size(); 
        disk::dynamic_matrix<T> K = disk::dynamic_matrix<T>::Zero(Ne, Ne);
        disk::dynamic_matrix<T> M = disk::dynamic_matrix<T>::Zero(Ne, Ne);
        disk::dynamic_vector<T> dummy = disk::dynamic_vector<T>::Zero(Ne);

        auto qps = integrate(msh, cl, 2*Ne);
        for (auto& qp : qps) {
            auto [B1, gB1] = cdata.eval_bases(qp.point());
            K += qp.weight() * gB1 * gB1.transpose();
            M += qp.weight() * B1 * B1.transpose();
        }

        assmK.assemble(msh, cl, K, dummy);
        assmM.assemble(msh, cl, M, dummy);
    }
    assmK.finalize();
    assmM.finalize();

    disk::solvers::feast_eigensolver_params<T> fep;
    fep.verbose = 1;
    fep.min_eigval = min_eigval;
    fep.max_eigval = max_eigval;
    fep.subspace_size = subspace_size;
    fep.tolerance = 8;
    fep.max_iter = 10;
    fep.fis = disk::solvers::feast_inner_solver::mumps;

    disk::dynamic_matrix<T> eigvecs;
    disk::dynamic_vector<T> eigvals;

    disk::solvers::feast(fep, assmK.LHS, assmM.LHS, eigvecs, eigvals);

    std::cout << eigvals.transpose() << std::endl;

    for (size_t eignum = 0; eignum < eigvals.size(); eignum++) {

        std::vector<T> u_data;
        for (size_t i = 0; i < msh.cells_size(); i++) {
            auto cl = msh.cell_at(i);
            const bmcd& cdata = local_cell_data[i];
            auto Ne = cdata.complex_vertices.size(); 

            auto [B1, gB1] = cdata.eval_bases(barycenter(msh, cl));
        
            auto locsol = assmK.take_local_solution(msh, cl, eigvecs.col(eignum));
            u_data.push_back( locsol.dot(B1) );
        }

        silo.add_variable("mesh", "u_"+std::to_string(eignum),
            u_data, disk::zonal_variable_t);
    }

    return 0;
}