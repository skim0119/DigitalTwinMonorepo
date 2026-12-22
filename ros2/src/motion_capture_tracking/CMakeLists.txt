cmake_minimum_required(VERSION 3.22)
project(motion_capture_tracking)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(motion_capture_tracking_interfaces REQUIRED)
find_package(Eigen3 REQUIRED)

include(FetchContent)
# VRPN rejects sources nested inside the package binary directory.
set(FETCHCONTENT_BASE_DIR "${CMAKE_BINARY_DIR}/../mocap-deps")
set(FETCHCONTENT_UPDATES_DISCONNECTED ON)
foreach(feature BUILD_PYTHON_BINDINGS BUILD_EXAMPLE ENABLE_QUALISYS
                ENABLE_OPTITRACK_CLOSED_SOURCE ENABLE_VICON ENABLE_FZMOTION)
  set(LIBMOTIONCAPTURE_${feature} OFF CACHE BOOL "" FORCE)
endforeach()
# Linux receives multicast on the wildcard address. Keep interface_ip for
# group membership only, otherwise frames addressed to the group are lost.
FetchContent_Declare(mocap
  GIT_REPOSITORY https://github.com/IMRCLab/libmotioncapture.git
  GIT_TAG 860c2232f0555245b4076946c62526393be3b74c
  GIT_SUBMODULES deps/vrpn
  PATCH_COMMAND sed -i "s/listen_address_boost, port_data/udp::v4(), port_data/" src/optitrack.cpp
)
FetchContent_MakeAvailable(mocap)

# NatNet 4.2 added fields before the rigid-body marker list. We only
# need the common prefix. Use the record length supplied since 4.1.
set(optitrack "${mocap_SOURCE_DIR}/src/optitrack.cpp")
file(READ "${optitrack}" source)
if(NOT source MATCHES "const char\\* body_end")
  string(REPLACE "\n            char szName[MAX_NAMELENGTH];"
    "\n            const char* body_end = ptr + description_size;\n            char szName[MAX_NAMELENGTH];"
    source "${source}")
  string(REPLACE "// Per-marker data (NatNet 3.0 and later)"
    "if (description_size > 0) { ptr = body_end; continue; }"
    source "${source}")
  file(WRITE "${optitrack}" "${source}")
endif()

set(STREAM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../stream-mocap")
add_executable(stream-mocap ${STREAM_DIR}/main.cpp)
target_compile_features(stream-mocap PRIVATE cxx_std_17)
target_include_directories(stream-mocap PRIVATE ${mocap_SOURCE_DIR}/include)
target_link_libraries(stream-mocap PRIVATE libmotioncapture Eigen3::Eigen)
install(TARGETS stream-mocap DESTINATION bin)

add_executable(motion_capture_tracking_node node.cpp)
target_compile_features(motion_capture_tracking_node PRIVATE cxx_std_17)
target_include_directories(motion_capture_tracking_node PRIVATE ${mocap_SOURCE_DIR}/include ${STREAM_DIR})
target_link_libraries(motion_capture_tracking_node PRIVATE libmotioncapture Eigen3::Eigen
  rclcpp::rclcpp tf2_ros::tf2_ros ${geometry_msgs_TARGETS}
  ${sensor_msgs_TARGETS} ${motion_capture_tracking_interfaces_TARGETS})

install(TARGETS motion_capture_tracking_node DESTINATION lib/${PROJECT_NAME})
# The experiment runner starts the same node with its own name and parameters.
install(CODE "file(CREATE_LINK motion_capture_tracking_node
  \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/lib/${PROJECT_NAME}/spirob_natnet_receiver\" SYMBOLIC)")
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})
ament_package()
