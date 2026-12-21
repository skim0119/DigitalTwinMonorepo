// Adapted from UIUC-Robotics/motion_capture_tracking (see ../LICENSE).
#include "frame.hpp"
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <memory>
#include <libmotioncapture/optitrack.h>
#include <libmotioncapture/vrpn.h>
#include <motion_capture_tracking_interfaces/msg/named_pose_array.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2_ros/transform_broadcaster.h>

using motion_capture_tracking_interfaces::msg::NamedPoseArray;
using sensor_msgs::msg::PointCloud2;

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("motion_capture_tracking");
  const auto type = node->declare_parameter<std::string>("type", "vrpn");
  const auto host = node->declare_parameter<std::string>("hostname", "localhost");
  std::unique_ptr<libmotioncapture::MotionCapture> source;
  if (type == "vrpn") {
    source = std::make_unique<libmotioncapture::MotionCaptureVrpn>(host);
  } else if (type == "optitrack") {
    auto ip = node->declare_parameter<std::string>("interface_ip", "0.0.0.0");
    source = std::make_unique<libmotioncapture::MotionCaptureOptitrack>(host, ip);
  } else {
    RCLCPP_ERROR(node->get_logger(), "Expected vrpn or optitrack, got %s", type.c_str());
    return 1;
  }

  auto poses = node->create_publisher<NamedPoseArray>("poses", 1);
  auto clouds = node->create_publisher<PointCloud2>("pointCloud", 1);
  tf2_ros::TransformBroadcaster broadcaster(node);
  PointCloud2 cloud;
  cloud.header.frame_id = "world";
  cloud.height = 1;
  cloud.is_dense = true;
  sensor_msgs::PointCloud2Modifier fields(cloud);
  using Field = sensor_msgs::msg::PointField;
  fields.setPointCloud2Fields(3, "x", 1, Field::FLOAT32, "y", 1, Field::FLOAT32,
                              "z", 1, Field::FLOAT32);

  // Only the paired benchmark inherits a socket from the launcher.
  const char* mirror = std::getenv("SPIROB_BENCHMARK_FD");
  const int fd = mirror ? std::stoi(mirror) : -1;
  stream_mocap::Frame direct;
  uint64_t sequence = 0;
  while (rclcpp::ok()) {
    source->waitForNextFrame();
    cloud.header.stamp = node->now();
    const auto &bodies = source->rigidBodies();
    auto send_direct = [&] {
      direct.pack(sequence, rclcpp::Time(cloud.header.stamp).nanoseconds(), bodies);
      direct.send_to(fd);
    };
    if (fd >= 0 && !bodies.empty() && ++sequence % 2) send_direct();
    const auto &points = source->pointCloud();
    fields.resize(points.rows());
    if (!cloud.data.empty())
      std::memcpy(cloud.data.data(), points.data(), cloud.data.size());
    clouds->publish(cloud);

    NamedPoseArray frame;
    frame.header = cloud.header;
    std::vector<geometry_msgs::msg::TransformStamped> transforms;
    for (const auto &[name, body] : bodies) {
      auto &pose = frame.poses.emplace_back();
      pose.name = body.name();
      pose.pose.position.x = body.position().x();
      pose.pose.position.y = body.position().y();
      pose.pose.position.z = body.position().z();
      pose.pose.orientation.x = body.rotation().x();
      pose.pose.orientation.y = body.rotation().y();
      pose.pose.orientation.z = body.rotation().z();
      pose.pose.orientation.w = body.rotation().w();

      auto &tf = transforms.emplace_back();
      tf.header = frame.header;
      tf.child_frame_id = pose.name;
      tf.transform.translation.x = pose.pose.position.x;
      tf.transform.translation.y = pose.pose.position.y;
      tf.transform.translation.z = pose.pose.position.z;
      tf.transform.rotation = pose.pose.orientation;
      if (std::isnan(tf.transform.rotation.x))
        tf.transform.rotation = geometry_msgs::msg::Quaternion();
    }
    if (!frame.poses.empty()) {
      poses->publish(frame);
      // Alternate ordering to expose any first-sender advantage.
      if (fd >= 0 && sequence % 2 == 0) send_direct();
      broadcaster.sendTransform(transforms);
    }
  }
  rclcpp::shutdown();
}
