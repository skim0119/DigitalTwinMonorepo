cmake_minimum_required(VERSION 3.22)
project(motion_capture_tracking)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(motion_capture_tracking_interfaces REQUIRED)
find_package(Eigen3 REQUIRED)

set(STREAM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../stream-mocap")
include(${STREAM_DIR}/dependencies.cmake)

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
