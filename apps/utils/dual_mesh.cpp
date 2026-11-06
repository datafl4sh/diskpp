#include "diskpp/mesh/mesh.hpp"
#include "diskpp/mesh/meshgen.hpp"
#include "diskpp/mesh/mesh_dual.hpp"
#include "diskpp/output/silo.hpp"

int main(void)
{
    using T = double;
    disk::simplicial_mesh<T,2> pmsh;
    auto mesher = disk::make_simple_mesher(pmsh);
    mesher.refine();
    mesher.refine();

    auto avgdiam = disk::average_diameter(pmsh);
    disk::shake(pmsh, avgdiam/10, 42);

    auto dmsh = disk::compute_dual(pmsh);

    disk::silo_database silo;
    silo.create("dual.silo");
    silo.add_mesh(dmsh, "mesh");

    return 0;
}