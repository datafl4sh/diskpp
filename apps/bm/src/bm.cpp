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
#include "diskpp/mesh/mesh.hpp"
#include "diskpp/mesh/meshgen.hpp"
#include "diskpp/quadratures/quadratures.hpp"
#include "diskpp/solvers/direct_solvers.hpp"
#include "diskpp/solvers/eigensolvers.hpp"
#include "diskpp/output/silo.hpp"
#include "diskpp/methods/hho_slapl.hpp"
#include "sgr/sgr.hpp"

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
    if (argc != 2) {
        std::cout << "Please specify level.\n";
        return 1;
    }
    
    using T = double;
    using mesh_type = disk::generic_mesh<T,2>;
    using point_type = typename mesh_type::point_type;
    using bmcd = disk::bm_cell_data<mesh_type>;
    using bmbasis = typename bmcd::basis_type;
    using bmgradient = typename bmcd::gradient_type;

    mesh_type msh;
    auto mesher = disk::make_fvca5_hex_mesher(msh);
    mesher.make_level(std::stoull(argv[1]));
    auto avgh = disk::average_diameter(msh);
    disk::shake(msh, avgh/10, 42);

    source<mesh_type> f;

    disk::silo_database silo;

    silo.create("bm.silo");
    silo.add_mesh(msh, "mesh");

    disk::hho::slapl::degree_info di(0);
    std::vector<bool> dirfaces( msh.faces_size(), false );
    auto assm = disk::hho::slapl::make_assembler(msh, di, dirfaces);
    auto assmM = disk::hho::slapl::make_assembler(msh, di, dirfaces);

    Eigen::Matrix<T, Eigen::Dynamic, 2> vecs;
    vecs.resize(msh.cells_size(), 2);

    for (size_t i = 0; i < msh.cells_size(); i++) {
        const auto& cl = msh.cell_at(i);
        auto bar = barycenter(msh, cl);
        auto pts = points(msh, cl);

        bmcd cdata(msh, cl);

        auto Ne = cdata.complex_vertices.size();
        //std::cout << "############################# faces: " << Ne << std::endl;
        //std::cout << " -> cdata.pivot_idx = " << cdata.pivot_idx << "\n";
        auto fcs = faces(msh, cl);
        //rot(fcs.begin(), fcs.end(), cdata.pivot_idx);
        for (auto& fc : fcs) {
            bmbasis v = bmbasis::Zero(Ne);
            auto qps = integrate(msh, fc, Ne-2);
            for (auto& qp : qps) {
                auto [B, gB] = cdata.eval_bases(qp.point());
                v += qp.weight() * B;
            }
            //std::cout << "  " << v.transpose()/measure(msh, fc) << "\n";
        
            auto [B1, gB1] = cdata.eval_bases(barycenter(msh, fc));
            //std::cout << gB1.rowwise().sum() << std::endl;
            //std::cout << B1.sum() << std::endl;
        }

        disk::dynamic_matrix<T> lhs = disk::dynamic_matrix<T>::Zero(Ne, Ne);
        disk::dynamic_matrix<T> M = disk::dynamic_matrix<T>::Zero(Ne, Ne);
        disk::dynamic_vector<T> rhs = disk::dynamic_vector<T>::Zero(Ne);

        auto qps = integrate(msh, cl, 2*Ne);
        for (auto& qp : qps) {
            auto [B1, gB1] = cdata.eval_bases(qp.point());
            lhs += qp.weight() * gB1 * gB1.transpose();
            //M += qp.weight() * B1 * B1.transpose();
            rhs += qp.weight() * f(qp.point()) * B1;
        }

        for (auto& fc : fcs) {
            auto bi = msh.boundary_info(fc);
            if ( not bi.is_boundary() ) {
                continue;
            }

            auto fqps = integrate(msh, fc, 2*Ne);
            if (bi.tag() == 0) {
                /* robin */
                for (auto& qp : fqps) {
                    auto [B1, gB1] = cdata.eval_bases(qp.point());
                    lhs += qp.weight() * B1 * B1.transpose();
                }
            } else {
                /* steklov */
                for (auto& qp : fqps) {
                    auto [B1, gB1] = cdata.eval_bases(qp.point());
                    M += qp.weight() * B1 * B1.transpose();
                }
            }
        }

        assm.assemble(msh, cl, lhs, rhs);
        assmM.assemble(msh, cl, M, rhs);

#if 0
        std::cout << "*****\n";
        cmat<mesh_type> M = cmat<mesh_type>::Identity(pts.size(), pts.size());
        M(0, M.cols()-1) = cdata.cosines(0);
        for (size_t i = 1; i < M.rows(); i++) {
            M(i, i-1) = cdata.cosines(i);
        }
        std::cout << M.real() << "\n\n";

        std::cout << "*****\n";
        for (const auto& z : cdata.complex_vertices) {
            auto [Pval, pval, pder]  = cdata.eval_pi(z);
            std::cout << Pval.transpose().real() << std::endl;
            //std::cout << pval.transpose() << std::endl;
            //std::cout << pder.transpose() << std::endl;
        }

        cmat<mesh_type> M = cmat<mesh_type>::Identity(pts.size(), pts.size());
        M(0, M.cols()-1) = cdata.cosines(0);
        for (size_t i = 1; i < M.rows(); i++) {
            M(i, i-1) = cdata.cosines(i);
        }

        cmat<mesh_type> I = cmat<mesh_type>::Identity(pts.size(), pts.size());
        cmat<mesh_type> ret = cmat<mesh_type>::Zero(pts.size(), pts.size());

        for (size_t i = 0; i < pts.size(); i++) {
            ret.col(i) = cdata.solveU( cdata.solveL(M.col(i)) );
        }        

        std::cout << "******************\n";
        std::cout << ret.real() << "\n\n";
#endif

        //std::cout << cdata.alpha << "\n\n";
    }

    assm.finalize();
    assmM.finalize();

    disk::dynamic_vector<T> sol;
    disk::solvers::sparse_lu(assm.LHS, assm.RHS, sol);

    std::cout << "h = " << disk::average_diameter(msh) << std::endl;

    disk::solvers::feast_eigensolver_params<T> fep;
    fep.verbose = 1;
    fep.min_eigval = 0;
    fep.max_eigval = 5;
    fep.subspace_size = 20;
    fep.tolerance = 8;
    fep.max_iter = 10;
    fep.fis = disk::solvers::feast_inner_solver::mumps;

    disk::dynamic_matrix<T> eigvecs;
    disk::dynamic_vector<T> eigvals;

    disk::solvers::feast(fep, assm.LHS, assmM.LHS, eigvecs, eigvals);

    std::cout << eigvals.transpose() << std::endl;

    /*
    disk::dynamic_vector<T> eigvals_ref = disk::dynamic_vector<T>::Zero(eigvals.size());

    int k = 0;
    for (int m = 1; m < 4; m++) {
        for (int n = 1; n < 4; n++) {
            if (m+n > 4) {
                continue;
            }

            eigvals_ref(k++) = M_PI*M_PI*(m*m+n*n);
        }
    }

    std::sort(eigvals_ref.begin(), eigvals_ref.end());

    std::cout << eigvals_ref.transpose() << std::endl;

    
    std::cout << std::setprecision(15);
    std::cout << (eigvals - eigvals_ref).transpose() << std::endl;

    */

    std::vector<T> u_data;
    std::vector<T> pivots;

    T L2err = 0.0;

    auto u = solution<mesh_type>();

    size_t i = 0;
    for (auto& cl : msh) {
        bmcd cdata(msh, cl);

        auto [B1, gB1] = cdata.eval_bases(barycenter(msh, cl));
    
        auto locsol = assm.take_local_solution(msh, cl, sol);
        u_data.push_back( locsol.dot(B1) );

        auto Ne = cdata.complex_vertices.size();
        auto qps = integrate(msh, cl, 2*Ne);
        for (auto& qp : qps) {
            auto [B2, gB2] = cdata.eval_bases(qp.point());
            auto uh = locsol.dot(B2);
            L2err += qp.weight() * (uh - u(qp.point())) * (uh - u(qp.point()));
        }
        pivots.push_back( cdata.pivot_idx );
    } 

    std::cout << "L2 error = " << std::sqrt(L2err) << std::endl;

    silo.add_variable("mesh", "ptrs", vecs, disk::zonal_variable_t);
    silo.add_variable("mesh", "u", u_data, disk::zonal_variable_t);
    silo.add_variable("mesh", "pivot_idx", pivots, disk::zonal_variable_t);
    

    return 0;
}