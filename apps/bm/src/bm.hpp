/*
 * DISK++, a template library for DIscontinuous SKeletal methods.
 *
 * Matteo Cicuttin (C) 2023
 * matteo.cicuttin@polito.it
 *
 * Politecnico di Torino - DISMA
 * Dipartimento di Matematica
 */

#pragma once

#define PIVOT_VERTEX_POS 1

namespace disk {

namespace priv {

template<typename Mesh>
using rvec = disk::dynamic_vector<
        typename Mesh::coordinate_type
    >;

template<typename Mesh>
using rmat = disk::dynamic_matrix<
        typename Mesh::coordinate_type
    >; 

template<typename Mesh>
using rgrad = Eigen::Matrix<
        typename Mesh::coordinate_type,
        Eigen::Dynamic,
        2
    >; 

template<typename Mesh>
using cvec = disk::dynamic_vector<
    std::complex<
        typename Mesh::coordinate_type
        >
    >; 

template<typename Mesh>
using cmat = disk::dynamic_matrix<
    std::complex<
        typename Mesh::coordinate_type
        >
    >; 

} // namespace priv

template<disk::mesh_2D Mesh>
typename Mesh::coordinate_type
signed_shoelace(const Mesh& msh, const typename Mesh::cell_type& cl)
{
    using scal = Mesh::coordinate_type;

    scal signed_area = 0.0;
    auto pts = points(msh, cl);

    for (size_t i = 0; i < pts.size(); ++i) {
        const auto& curr = pts[i];
        const auto& next = pts[(i + 1) % pts.size()];

        signed_area += curr.x() * next.y()
                     - next.x() * curr.y();
    }

    return signed_area / 2.0;
}

template<typename It>
void rot(It begin, It end, size_t pivot_pos)
{
    assert(pivot_pos < std::distance(begin,end));
    if (pivot_pos <= PIVOT_VERTEX_POS) {
        std::rotate(begin, end - (PIVOT_VERTEX_POS-pivot_pos), end);
    } else {
        std::rotate(begin, begin + (pivot_pos-PIVOT_VERTEX_POS), end);
    }
}

template<typename It>
void unrot(It begin, It end, size_t pivot_pos)
{
    assert(pivot_pos < std::distance(begin,end));
    if (pivot_pos <= PIVOT_VERTEX_POS) {
        std::rotate(begin, begin + (PIVOT_VERTEX_POS-pivot_pos), end);
    } else {
        std::rotate(begin, end - (pivot_pos-PIVOT_VERTEX_POS), end);
    }
}

template<disk::mesh_2D Mesh>
struct bm_cell_data
{
    using mesh_type = Mesh;
    using cell_type = typename mesh_type::cell_type;
    using point_type = typename mesh_type::point_type;
    using T = typename Mesh::coordinate_type;
    using complex = std::complex<T>;
    using vec2 = disk::static_vector<T,2>;
    
    size_t              pivot_idx;
    priv::rvec<Mesh>    cosines;
    priv::cvec<Mesh>    complex_vertices;
    priv::cvec<Mesh>    complex_tangents;
    priv::cvec<Mesh>    complex_tangents_normalized;
    priv::rvec<Mesh>    edge_lengths;
    priv::cmat<Mesh>    alpha;
    std::vector<point_type>     face_barycenters;
    std::vector<size_t> face_offsets;
    std::vector<size_t> local_face_offsets;
    std::vector<size_t> conv;

    using basis_type = priv::rvec<Mesh>;
    using gradient_type = priv::rgrad<Mesh>;

private:
    void compute_pivot_vertex(const mesh_type& msh, const cell_type& cl)
    {
        auto pts = points(msh, cl);
        cosines = priv::rvec<mesh_type>::Zero(pts.size());
        for (size_t i = 0; i < pts.size(); i++)
        {
            size_t pp = (i == 0) ? pts.size()-1 : i-1;
            size_t pc = i;
            size_t pn = (i+1)%pts.size();
            auto va = (pts[pp] - pts[pc]).to_vector();
            auto vb = (pts[pn] - pts[pc]).to_vector();
            va = va/va.norm();
            vb = vb/vb.norm();
            cosines[i] = va.dot(vb);
        }

        pivot_idx = 0;
        for (size_t i = 1; i < cosines.size(); i++) {
            if ( std::abs(cosines[i]) < std::abs(cosines[pivot_idx]) ) {
                pivot_idx = i;
            }
        }
        assert(pivot_idx < cosines.size());
        
        rot(cosines.begin(), cosines.end(), pivot_idx);
    }

    void compute_complex_vertices(const mesh_type& msh, const cell_type& cl)
    {   
        using face_type = typename mesh_type::face_type;
        using node_id_type = typename mesh_type::node_type::id_type;

        auto ptids = cl.point_ids();
        for (size_t i = 0; i < ptids.size(); i++) {
            auto p1 = ptids[i];
            auto p2 = ptids[(i+1)%ptids.size()];
            auto fc = face_type(node_id_type{p1},node_id_type{p2});
            face_offsets.push_back( offset(msh, fc) );
        }

        auto fcs = faces(msh, cl);
        local_face_offsets.resize( face_offsets.size() );
        for (size_t i = 0; i < fcs.size(); i++) {
            local_face_offsets[i] = offset(msh, fcs[i]);
        }

        conv.resize( face_offsets.size() );
        for (size_t i = 0; i < fcs.size(); i++) {
            for (size_t j = 0; j < fcs.size(); j++) {
                if (face_offsets[i] == local_face_offsets[j]) {
                    conv[i] = j;
                }
            }
        }


        auto pts = points(msh, cl);
        complex_vertices = priv::cvec<mesh_type>::Zero(pts.size());
        std::transform(pts.begin(), pts.end(), complex_vertices.begin(),
            [](const point_type& pt) { return std::complex(pt.x(), pt.y()); }
        );
        
        rot(complex_vertices.begin(), complex_vertices.end(), pivot_idx);

        complex_tangents = priv::cvec<mesh_type>::Zero(pts.size());
        for (size_t i = 0; i < pts.size(); i++) {
            auto m = i;
            auto n = (i+1)%pts.size();
            complex_tangents(m) = complex_vertices(n) - complex_vertices(m);
            auto cbar = 0.5 * (complex_vertices(n) + complex_vertices(m));
            face_barycenters.push_back( {cbar.real(), cbar.imag()} );
        }

        edge_lengths = priv::rvec<mesh_type>::Zero(pts.size());
        std::transform( complex_tangents.begin(), complex_tangents.end(),
            edge_lengths.begin(), [](const auto& v) { return std::abs(v); }
        );
        
        complex_tangents_normalized =
            complex_tangents.array() / edge_lengths.array();
    }

    void compute_alpha()
    {
        const auto& cvtx = complex_vertices;
        alpha = priv::cmat<Mesh>::Zero(cvtx.size(), cvtx.size());

        for (size_t i = 0; i < cvtx.size(); i++) {
            for (size_t j = 0; j < cvtx.size(); j++) {
                auto ipj = (i+j) % cvtx.size();
                alpha(i,j) = 1./(cvtx[i] - cvtx[ipj]); 
            }
        }
    }

public:

    bm_cell_data(const Mesh& msh, const cell_type& cl)
    {
        compute_pivot_vertex(msh, cl);
        compute_complex_vertices(msh, cl);
        compute_alpha();
    }

    priv::rvec<Mesh> solveL(const priv::rvec<Mesh>& v) const
    {
        priv::rvec<Mesh> ret = priv::rvec<Mesh>::Zero(v.size());
        ret(0) = v(0);
        for (size_t i = 1; i < v.size(); i++) {
            ret(i) = v(i) - cosines(i)*ret(i-1);
        }
        return ret;
    }

    priv::rvec<Mesh> solveU(const priv::rvec<Mesh>& v) const
    {
        priv::rvec<Mesh> cosprods = priv::rvec<Mesh>::Zero(cosines.size());
        cosprods(0) = cosines(0);
        for (size_t i = 1; i < v.size(); i++) {
            cosprods(i) = -1.0*cosprods(i-1)*cosines(i);
        }
        cosprods(cosprods.size()-1) = 1.0 + cosprods(cosprods.size()-1);

        priv::rvec<Mesh> ret = priv::rvec<Mesh>::Zero(v.size());
        ret(v.size()-1) = v(v.size()-1)/cosprods(cosprods.size()-1);
        assert(v.size() > 0);
        size_t r = v.size()-1;
        while (r --> 0) {
            ret(r) = v(r) - cosprods(r)*ret(ret.size()-1);
        }
        return ret;
    }

    priv::rvec<Mesh> applyH(const priv::rvec<Mesh>& v) const
    {
        priv::rvec<Mesh> ret = priv::rvec<Mesh>::Zero(v.size());
        for (size_t i = 0; i < v.size(); i++) {
            ret(i) = v(i)*std::abs( complex_tangents(i) );
        }
        return ret;
    }

    auto eval_pi(const complex& z) const
    {   
        auto Ne = complex_vertices.size();

        priv::cvec<Mesh> Pval = priv::cvec<Mesh>::Zero(Ne);
        priv::cvec<Mesh> pval = priv::cvec<Mesh>::Zero(Ne);
        priv::cvec<Mesh> pder = priv::cvec<Mesh>::Zero(Ne);

        for (size_t i = 0; i < Ne; i++) {
            size_t idx = (i + Ne - 2) % Ne;
            complex diff_ = z - complex_vertices(idx);
            complex Pval_ = 1.0 + alpha(i, Ne-1)*diff_;
            complex pval_ = alpha(i, Ne-1);
            complex pder_ = 0;
            for (size_t l = Ne-2; l > 0; l--) {
                auto jdx = (i+l-1) % Ne;
                diff_ = z - complex_vertices(jdx);
                pder_ = alpha(i, l)*(2.0*pval_+diff_*pder_) ;
                pval_ = alpha(i, l)*(Pval_+diff_*pval_);
                Pval_ = 1.0 + alpha(i, l)*diff_*Pval_;
            }

            Pval(i) = Pval_; // must be lagrangian
            pval(i) = pval_;
            pder(i) = pder_; 
        }

        return std::tuple{Pval, pval, pder};
    }

    auto eval_pi(const point_type& pt) const
    {
        return eval_pi({pt.x(), pt.y()});
    }


    auto eval_btilde(const complex& z) const
    {
        auto Ne = complex_vertices.size();

        auto& normtan = complex_tangents_normalized;
        auto [Pval, pval, pder] = eval_pi(z);

        priv::rvec<Mesh> bt  = - (pval.array() * normtan.array()).real();
        priv::rvec<Mesh> bxt = - (pder.array() * normtan.array()).real();
        priv::rvec<Mesh> byt =   (pder.array() * normtan.array()).imag();
    
        return std::tuple{bt, bxt, byt};
    }

    auto eval_btilde(const point_type& pt) const
    {
        return eval_btilde(complex{pt.x(), pt.y()});
    }

    auto eval_b(const complex& z) const
    {
        auto [bt, bxt, byt] = eval_btilde(z);

        priv::rvec<Mesh> b  = applyH( solveU( solveL( bt ) ) );
        priv::rvec<Mesh> bx = applyH( solveU( solveL( bxt ) ) );
        priv::rvec<Mesh> by = applyH( solveU( solveL( byt ) ) );

        return std::tuple{b, bx, by};
    }

    auto
    eval_bases(const std::complex<double>& z) const
    {
        auto Ne = complex_vertices.size();

        auto [b, bx, by] = eval_b(z);

        auto c2p = [](const std::complex<T>& z) {
            return point_type{z.real(), z.imag()};
        };

        point_type v1 = c2p(complex_vertices(0));
        point_type v2 = c2p(complex_vertices(1));
        point_type v3 = c2p(complex_vertices(2));

        auto invAreaT = 2.0/det(v2-v1,v3-v1);
        auto m1 = (v1+v3)/2.0;
        auto m2 = (v2+v1)/2.0;
        auto m3 = (v3+v2)/2.0;
        auto r1 = [&](const point_type& x) { return invAreaT*det(x-m1, v2-v1); };
        auto r2 = [&](const point_type& x) { return invAreaT*det(x-m2, v3-v2); };
        auto r3 = [&](const point_type& x) { return invAreaT*det(x-m3, v1-v3); };

        vec2 gr1z = invAreaT*vec2{v2.y() - v1.y(), v1.x() - v2.x()};
        vec2 gr2z = invAreaT*vec2{v3.y() - v2.y(), v2.x() - v3.x()};
        vec2 gr3z = invAreaT*vec2{v1.y() - v3.y(), v3.x() - v1.x()};

        Eigen::Matrix<T, 3, Eigen::Dynamic> tij =
            Eigen::Matrix<T, 3, Eigen::Dynamic>::Zero(3, Ne);

        for (size_t i = 0; i < Ne; i++) {
            auto mf = face_barycenters[i];
            tij(0, i) = r1(mf);
            tij(1, i) = r2(mf);
            tij(2, i) = r3(mf);
        }

        size_t J = 0;
        for (size_t i = 1; i < Ne; i++) {
            if ( std::abs(tij(2,J)) < std::abs(tij(2,i)) ) {
                J = i;
            }
        }
        assert (J < Ne);

        auto r1z = r1( c2p(z) );
        auto r2z = r2( c2p(z) );
        auto r3z = r3( c2p(z) );

        T sub1 = 0.0, sub2 = 0.0, sub3 = 0.0;
        vec2 gsub1{0,0}, gsub2{0,0}, gsub3{0,0};

        priv::rvec<Mesh> B = priv::rvec<Mesh>::Zero(Ne);
        priv::rgrad<Mesh> gB = priv::rgrad<Mesh>::Zero(Ne, 2);
        for (size_t i = 2; i < Ne; i++) {
            B(i) = b(i);
            gB(i, 0) = bx(i);
            gB(i, 1) = by(i);

            if (i != J) {
                sub3 += tij(2,i)*B(i);
                gsub3 += tij(2,i)*gB.row(i);
            }
        }
        B(J) = (r3z - sub3)/tij(2,J);
        gB.row(J) = (gr3z - gsub3)/tij(2,J);

        for (size_t i = 2; i < Ne; i++) {
            sub1 += tij(0,i)*B(i);
            sub2 += tij(1,i)*B(i);
            gsub1 += tij(0,i)*gB.row(i);
            gsub2 += tij(1,i)*gB.row(i);
        }
        
        B(0) = r1z - sub1;
        B(1) = r2z - sub2;
        
        gB.row(0) = gr1z - gsub1;
        gB.row(1) = gr2z - gsub2;
        
        
        std::vector<size_t> shift(Ne);
        std::iota(shift.begin(), shift.end(), 0);
        unrot(shift.begin(), shift.end(), pivot_idx);

        priv::rvec<Mesh> Bret = priv::rvec<Mesh>::Zero(Ne);
        priv::rgrad<Mesh> gBret = priv::rgrad<Mesh>::Zero(Ne, 2);

        for (size_t i = 0; i < Ne; i++) {
            Bret(conv[i]) = B(shift[i]);
            gBret.row(conv[i]) = gB.row(shift[i]); 
        }

        return std::pair{Bret, gBret};
    }

    auto
    eval_bases(const point_type& pt) const {
        return eval_bases(complex{pt.x(), pt.y()});
    }

};


} // namespace disk