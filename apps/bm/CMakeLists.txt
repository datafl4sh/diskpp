cmake_minimum_required(VERSION 3.30)
project(bm)

######################################################################
## Required C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(bm src/bm.cpp)
target_link_libraries(bm diskpp::diskpp)
install(TARGETS bm RUNTIME DESTINATION bin)

add_executable(bm_poisson src/bm_poisson.cpp)
target_link_libraries(bm_poisson diskpp::diskpp)
install(TARGETS bm_poisson RUNTIME DESTINATION bin)

add_executable(bm_lapl_eigs src/bm_lapl_eigs.cpp)
target_link_libraries(bm_lapl_eigs diskpp::diskpp)
install(TARGETS bm_lapl_eigs RUNTIME DESTINATION bin)

add_executable(bm_tests src/bm_tests.cpp)
target_link_libraries(bm_tests diskpp::diskpp)
install(TARGETS bm_tests RUNTIME DESTINATION bin)