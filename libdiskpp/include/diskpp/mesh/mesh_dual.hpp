/*
 * DISK++, a template library for DIscontinuous SKeletal methods.
 *
 * Matteo Cicuttin (C) 2026
 * matteo.cicuttin@polito.it
 *
 * Politecnico di Torino - DISMA
 * Dipartimento di Matematica
 */

#pragma once

#include <vector>
#include <unordered_map>
#include <list>

#include "mesh.hpp"

namespace disk {

enum class dual_type {
    barycentric
};

template<mesh_2D Mesh>
auto
select_faces(const Mesh& msh, const std::vector<size_t>& clids,
    const std::vector<size_t>& fcids)
{
    /* Assumes clids and fcids sorted */
    std::vector<size_t> all_fcids;
    for (const auto& clid : clids) {
        const auto& cl = msh.cell_at(clid);
        auto fcs = faces(msh, cl);
        for (auto& fc : fcs) {
            all_fcids.push_back( offset(msh, fc) );
        }
    }

    std::sort(all_fcids.begin(), all_fcids.end());
    all_fcids.erase(
        std::unique(all_fcids.begin(), all_fcids.end()), all_fcids.end()
    );

    std::vector<size_t> ret;
    std::set_intersection(all_fcids.begin(), all_fcids.end(),
        fcids.begin(), fcids.end(), std::back_inserter(ret));
    
    return ret;
}

struct dual_fragment {
    size_t  face_ccw_id;        /* face in the CCW direction */
    std::optional<size_t>   ccw_bnd_id;
    size_t  face_cw_id;         /* face in the CW direction */
    std::optional<size_t>   cw_bnd_id;
    size_t  cell_id;            /* primal cell id */
    size_t  shared_node_id;     /* primal node id */
    size_t  domain_tag;         /* cell domain tag, inherited from primal */
};

inline std::ostream&
operator<<(std::ostream& os, const dual_fragment& df)
{
    os << df.face_ccw_id << ", " << df.face_cw_id << ", ";
    os << df.cell_id << ", " << df.shared_node_id << ", ";
    os << df.domain_tag;
    return os;
}

using face_to_cells = std::pair<
    std::optional<size_t>,
    std::optional<size_t>
>;

using n2c_type = std::vector<std::unordered_map<size_t, std::vector<size_t>>>;
using n2f_type = std::vector<std::vector<size_t>>;
using f2c_type = std::vector<face_to_cells>;

struct connectivity {
    n2c_type            node_to_cells;
    n2f_type            node_to_faces;
    f2c_type            face_to_cells;
    std::vector<bool>   isbnd; /* which node of primal mesh is on bnd */
};

void add_cell(face_to_cells& f2c, size_t cellid)
{
    if (not f2c.first) {
        f2c.first = cellid;
        return;
    }
    if (not f2c.second) {
        f2c.second = cellid;
        return;
    }

    throw std::invalid_argument("A face cannot be shared by more than two cells");
}


template<mesh_2D Mesh>
void
make_connectivity(const Mesh& pmsh, connectivity& conn)
{
    auto p_stor = pmsh.backend_storage();


    conn.node_to_cells.resize( pmsh.points_size() );
    conn.face_to_cells.resize( pmsh.faces_size() );
    for (size_t clid = 0; clid < pmsh.cells_size(); clid++) {
        const auto& cl = pmsh.cell_at(clid);
        auto di = pmsh.domain_info(cl);
        auto ptids = cl.point_ids();
        for (auto& ptid : ptids) {
            conn.node_to_cells[ptid][di.tag()].push_back(clid);
        }

        auto fcs = faces(pmsh, cl);
        for (auto& fc : fcs) {
            auto fcid = offset(pmsh, fc);
            add_cell(conn.face_to_cells[fcid], clid); 
        }
    }

    /* Sort vecs in n2c to allow fast set intersection */
    for (auto& e : conn.node_to_cells) {
        for (auto& [did, clids] : e) {
            std::sort(clids.begin(), clids.end());
        }
    }

    conn.node_to_faces.resize( pmsh.points_size() );
    conn.isbnd.resize( pmsh.points_size(), false );
    for (size_t fcid = 0; fcid < pmsh.faces_size(); fcid++) {
        const auto& fc = pmsh.face_at(fcid);
        auto bi = pmsh.boundary_info(fc);
        auto ptids = fc.point_ids();
        for (auto& ptid : ptids) {
            conn.node_to_faces[ptid].push_back(fcid);
            if (bi.is_boundary()) {
                conn.isbnd[ptid] = true;
            }
        }
    }

    /* Sort vecs in n2f to allow fast set intersection */
    for (auto& e : conn.node_to_faces) {
        std::sort(e.begin(), e.end());
    }
}

template<mesh_2D Mesh>
using dual_mesh_type = generic_mesh<typename Mesh::coordinate_type, 2>;

struct renumbering_info {
    size_t  cell_offset;
    size_t  face_offset;
    size_t  bnd_offset;
    std::vector<std::optional<size_t>> bnd_ndid_p2d;

    size_t cell_p2d(size_t pclid) const {
        return pclid + cell_offset;
    }

    size_t face_p2d(size_t pfcid) const {
        return pfcid + face_offset;
    }

    size_t bnd_p2d(size_t pndid) const {
        return bnd_ndid_p2d[pndid].value(); /* crash if invalid */
    }
};

template<mesh_2D Mesh>
renumbering_info
make_dual_nodes(const Mesh& pmsh, const connectivity& pconn,
    dual_mesh_type<Mesh>& dmsh)
{
    auto p_stor = pmsh.backend_storage();
    auto d_stor = dmsh.backend_storage();
    using node_type = typename dual_mesh_type<Mesh>::node_type;

    renumbering_info ri;

    /* Barycenters of primal cells */
    ri.cell_offset = d_stor->points.size();
    for (size_t clid = 0; clid < pmsh.cells_size(); clid++) {
        const auto& pcl = pmsh.cell_at(clid);
        auto pbar = barycenter(pmsh, pcl);
        d_stor->points.push_back(pbar);
        d_stor->nodes.push_back(node_type{clid}); 
    }

    /* Barycenters of primal faces */
    ri.face_offset = d_stor->points.size();
    for (size_t fcid = 0; fcid < pmsh.faces_size(); fcid++) {
        const auto& fc = pmsh.face_at(fcid);
        auto bar = barycenter(pmsh, fc);
        d_stor->points.push_back(bar);
        d_stor->nodes.push_back(node_type{fcid});
    }

    /* Boundary nodes primal id to dual id */
    ri.bnd_ndid_p2d.resize(pmsh.points_size());

    /* Make the table mapping the ids of the boundary nodes in the primal
     * mesh to the boundary nodes in the dual mesh */
    ri.bnd_offset = d_stor->points.size();
    for (size_t ndid = 0; ndid < pmsh.points_size(); ndid++) {
        if (pconn.isbnd[ndid]) {
            auto new_ndid = d_stor->nodes.size();
            ri.bnd_ndid_p2d[ndid] = new_ndid;
            d_stor->points.push_back( p_stor->points[ndid] );
            d_stor->nodes.push_back(node_type{new_ndid});
        }
    }

    return ri;
}

using dual_fragments_type = std::vector<
    std::unordered_map<size_t, std::list<dual_fragment>>
    >;

template<typename T>
auto
signed_area(const triangular_mesh<T>& msh,
    const typename triangular_mesh<T>::cell_type& cl)
{
    auto pts = points(msh, cl);
    return det( pts[1]-pts[0], pts[2]-pts[0] );
}

template<typename T>
auto
collect_dual_fragments(const triangular_mesh<T>& msh)
{
    dual_fragments_type dual_fragments( msh.points_size() );
    for (size_t clid = 0; clid < msh.cells_size(); clid++) {
        const auto& cl = msh.cell_at(clid);
        auto di = msh.domain_info(cl);
        auto fcs = faces(msh, cl);
        assert(fcs.size() == 3);
        auto ptids = cl.point_ids();

        if (signed_area(msh, cl) < 0) {
            std::swap(fcs[0], fcs[2]);
            std::swap(ptids[1], ptids[2]);
        }

        auto fcid0 = offset(msh, fcs[0]);
        auto bi0 = msh.boundary_info(fcs[0]);
        std::optional<size_t> bnd0;
        if (bi0.is_boundary()) bnd0 = bi0.tag();

        auto fcid1 = offset(msh, fcs[1]);
        auto bi1 = msh.boundary_info(fcs[1]);
        std::optional<size_t> bnd1;
        if (bi0.is_boundary()) bnd1 = bi1.tag();

        auto fcid2 = offset(msh, fcs[2]);
        auto bi2 = msh.boundary_info(fcs[2]);
        std::optional<size_t> bnd2;
        if (bi2.is_boundary()) bnd2 = bi2.tag();

        dual_fragment dfrag0;
        dfrag0.face_ccw_id = fcid2;
        dfrag0.ccw_bnd_id = bnd2;
        dfrag0.face_cw_id = fcid0;
        dfrag0.cw_bnd_id = bnd0;
        dfrag0.cell_id = clid;
        dfrag0.domain_tag = di.tag();
        dfrag0.shared_node_id = ptids[0];
        dual_fragments[ptids[0]][di.tag()].push_back(dfrag0);

        dual_fragment dfrag1;
        dfrag1.face_ccw_id = fcid0;
        dfrag1.ccw_bnd_id = bnd0;
        dfrag1.face_cw_id = fcid1;
        dfrag1.cw_bnd_id = bnd1;
        dfrag1.cell_id = clid;
        dfrag1.domain_tag = di.tag();
        dfrag1.shared_node_id = ptids[1];
        dual_fragments[ptids[1]][di.tag()].push_back(dfrag1);

        dual_fragment dfrag2;
        dfrag2.face_ccw_id = fcid1;
        dfrag2.ccw_bnd_id = bnd1;
        dfrag2.face_cw_id = fcid2;
        dfrag2.cw_bnd_id = bnd2;
        dfrag2.cell_id = clid;
        dfrag2.domain_tag = di.tag();
        dfrag2.shared_node_id = ptids[2];
        dual_fragments[ptids[2]][di.tag()].push_back(dfrag2);
    }

    return dual_fragments;
}

void sort_dual_fragments(dual_fragments_type& dfrags)
{
    for (auto& domfrags : dfrags) {
        for (auto& [dom, frags] : domfrags) {
            if (frags.size() == 0) {
                continue;
            }
            /* Take a random fragment and move it to the sorted list */
            std::list<dual_fragment> sfrags;
            sfrags.splice(sfrags.end(), frags, frags.begin());

            while(frags.size() != 0) {
                bool spliced = false;
                /* Loop on the remaining fragments and */
                for (auto itor = frags.begin(); itor != frags.end(); /**/) {
                    if ((*itor).face_cw_id == sfrags.front().face_ccw_id) {
                        /* if frag cw id matches leftmost sfrags ccw id,
                         * attach to the front of the chain */            
                        auto cur = itor++;
                        sfrags.splice(sfrags.begin(), frags, cur);
                        spliced = true;
                    } else if ((*itor).face_ccw_id == sfrags.back().face_cw_id) {
                        /* otherwise if frag ccw id matches rightmost sfrags
                         * ccw id, attach to the back of the chain */  
                        auto cur = itor++;
                        sfrags.splice(sfrags.end(), frags, cur);
                        spliced = true;
                    } else {
                        /* otherwise just go to the next */
                        itor++;
                    }
                }

                /* If at least one fragment was not moved by the previous
                 * cycle then the fragment either does not belong to the dual
                 * cell or it has the wrong orientation. In both cases this
                 * means that the input data is invalid. */
                if (not spliced) {
                    throw std::invalid_argument("Invalid dual cell fragment");
                }
            }

            std::swap(frags, sfrags);
        }
    }
}

template<typename T>
void
populate_dual_mesh(generic_mesh<T,2> dmsh, const dual_fragments_type& dfrags,
    const renumbering_info& rinfo)
{
    using mesh_type = generic_mesh<T, 2>;
    using surface_type = typename mesh_type::surface_type;
    using edge_type = typename mesh_type::edge_type;
    using edge_id_type = typename mesh_type::edge_type::id_type;
    using node_type = typename mesh_type::node_type;
    using node_id_type = typename mesh_type::node_type::id_type;

    std::vector< std::pair<size_t, std::vector<size_t>> > surfs;

    auto d_stor = dmsh.backend_storage();
    std::vector<std::pair<std::optional<size_t>, edge_type>> edgelist;
    for (size_t ndid = 0; ndid < dfrags.size(); ndid++) {
        const auto& domfrags = dfrags[ndid];
        for (const auto& [dom, frags] : domfrags) {
            std::vector<size_t> nodelist;
            for (auto ritor = frags.rbegin(); ritor != frags.rend(); ritor++) {
                const dual_fragment& df = *ritor;
                assert(df.shared_node_id == ndid);
                size_t fccw_id = rinfo.face_p2d(df.face_ccw_id);
                size_t clid = rinfo.cell_p2d(df.cell_id);
                size_t fcw_id = rinfo.face_p2d(df.face_cw_id);
                nodelist.push_back( fcw_id );
                nodelist.push_back( clid );

                edgelist.push_back({df.cw_bnd_id,
                    edge_type(node_id_type{fcw_id}, node_id_type{clid})});
                edgelist.push_back({df.ccw_bnd_id,
                    edge_type(node_id_type{clid}, node_id_type{fccw_id})});
            }
            if (frags.front().face_ccw_id != frags.back().face_cw_id) {
                size_t fccw_id = rinfo.face_p2d(frags.front().face_ccw_id);
                size_t bnd_nd_id = rinfo.bnd_p2d(ndid);
                size_t fcw_id = rinfo.face_p2d(frags.back().face_cw_id);
                nodelist.push_back( fccw_id );
                nodelist.push_back( bnd_nd_id );
                edgelist.push_back( {frags.front().ccw_bnd_id,
                    edge_type(node_id_type{fccw_id}, node_id_type{bnd_nd_id}) });
                edgelist.push_back( { frags.back().cw_bnd_id, 
                    edge_type(node_id_type{bnd_nd_id}, node_id_type{fcw_id}) });
            }

            surfs.push_back( {dom, nodelist} );
        }
    }

    auto edge_sorter = [](const std::pair<std::optional<size_t>, edge_type>& a,
                          const std::pair<std::optional<size_t>, edge_type>& b)
    {
        return a.second < b.second;
    };

    auto edge_eq = [](const std::pair<std::optional<size_t>, edge_type>& a,
                          const std::pair<std::optional<size_t>, edge_type>& b)
    {
        return a.second == b.second;
    };


    std::sort(edgelist.begin(), edgelist.end(), edge_sorter);
    edgelist.erase(
        std::unique(edgelist.begin(), edgelist.end(), edge_eq),
        edgelist.end()
    );

    for (const auto& [id, e] : edgelist) {
        d_stor->edges.push_back(e);
        if (id) {
            d_stor->boundary_info.push_back(boundary_descriptor(*id, true));
        } else {
            d_stor->boundary_info.push_back(boundary_descriptor());
        }
    }

    auto surf_sorter = [](const std::pair<size_t, std::vector<size_t>>& a,
                          const std::pair<size_t, std::vector<size_t>>& b) {
        return a.second < b.second;
    };

    std::sort(surfs.begin(), surfs.end(), surf_sorter);

    for (auto& [dom, s] : surfs) {

        std::vector<typename edge_type::id_type> surface_edges;
        for (size_t ni = 0; ni < s.size(); ni++)
        {
            auto n1 = typename node_type::id_type(s[ni]);
            auto n2 = typename node_type::id_type(s[(ni+1)%s.size()]);

            edge_type edge(n1, n2);
            auto  edge_id = find_element_id(d_stor->edges.begin(), d_stor->edges.end(), edge);
            if (!edge_id.first)
            {
                std::cout << "Bad bug at " << __FILE__ << "(" << __LINE__ << ")" << std::endl;
                std::cout << "Edge " << edge << " not found\n";
                throw std::invalid_argument("Corrupted data structures");
            }

            surface_edges.push_back(edge_id.second);
        }

        auto surface = surface_type(surface_edges);
        surface.set_point_ids(s.begin(), s.end()); /* XXX: crap */
        d_stor->surfaces.push_back(surface);
        d_stor->subdomain_info.push_back(dom);
    }

    mark_internal_faces(dmsh);
}

template<mesh_2D Mesh>
auto
compute_dual(const Mesh& pmsh, dual_type dtype = dual_type::barycentric)
{
    using p_mesh_type = Mesh;
    using T = typename p_mesh_type::coordinate_type;  
    using d_mesh_type = generic_mesh<T, 2>;
    using node_type = typename d_mesh_type::node_type;
    using point_type = typename p_mesh_type::point_type;
    
    d_mesh_type dmsh;

    connectivity pconn;
    make_connectivity(pmsh, pconn);
    auto rinfo = make_dual_nodes(pmsh, pconn, dmsh);
    auto dfrags = collect_dual_fragments(pmsh);
    sort_dual_fragments(dfrags);
    populate_dual_mesh(dmsh, dfrags, rinfo);


    
#if 0
    std::vector<std::unordered_map<size_t,std::vector<dual_facet>>> dual_facets( pmsh.points_size() );

    using pt_id_pair = std::pair<point_type, size_t>;

    for (size_t ndid = 0; ndid < pmsh.points_size(); ndid++) {
        std::vector<pt_id_pair> points_with_ids;
        auto me = p_stor->points[ ndid ];
        /* Get faces around a node */
        const auto& fcids = n2f[ndid];
        /* Get cells around a node */
        for (auto& [dom, clids] : n2c[ndid]) {
            /* take only the faces departing from node ndid*/
            auto actual_fcids = select_faces(pmsh, clids, fcids);
            /* retrive their barycenters and put them in a list with their offsets */
            for (auto& afcid : actual_fcids) {
                auto afcbar = d_stor->points[pmsh.cells_size() + afcid];
                points_with_ids.push_back(
                    {afcbar , afcid}
                );
            }
            /* and do the same for cell barycenters */
            for (auto& clid : clids) {
                points_with_ids.push_back(
                    {d_stor->points[clid], clid}
                );
            }
        }
    }




    /* Start building dual cells */
    for (size_t ndid = 0; ndid < pmsh.points_size(); ndid++) {
        std::vector<pt_id_pair> points_with_ids;
        auto me = p_stor->points[ ndid ];
        const auto& fcids = n2f[ndid];
        for (auto& [dom, clids] : n2c[ndid]) { /* for each cell in domain dom */
            /* take only the faces departing from node ndid*/
            auto actual_fcids = select_faces(pmsh, clids, fcids);
            /* retrive their barycenters and put them in a list with their offsets */
            for (auto& afcid : actual_fcids) {
                points_with_ids.push_back(
                    {d_stor->points[pmsh.cells_size() + afcid], afcid}
                );
            }
            /* and do the same for cell barycenters */
            for (auto& clid : clids) {
                points_with_ids.push_back(
                    {d_stor->points[clid], clid}
                );
            }

            auto ccw_sorter = [&](const pt_id_pair& a, pt_id_pair& b) {
                auto va = a.first - me;
                auto vb = b.first - me;
                return std::atan2(va.y(), va.x()) < std::atan2(vb.y(), vb.x());
            };

            std::sort(points_with_ids.begin(), points_with_ids.end(), ccw_sorter);
            //if (isbnd[ndid]) {
            //    auto my_dual_id = bnd_ndid_p2d[ndid].value(); /* bug if crash */
            //    points_with_ids.push_back( {me, my_dual_id} );
            //}

            for (size_t i = 0; i < points_with_ids.size(); i++) {
                const auto N = points_with_ids.size();
                const auto& [pt1, id1] = points_with_ids[i]; 
                const auto& [pt2, id2] = points_with_ids[(i+1)%N];
                std::printf("line([%g,%g], [%g,%g])\n", pt1.x(), pt2.x(), pt1.y(), pt2.y());
            }
        }
    }

#endif

    return dmsh;
}


} // namespace disk