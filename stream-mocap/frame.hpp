#pragma once
#include <cstdint>
#include <string>
#include <sys/socket.h>

// Local, little-endian datagrams. A full socket drops a frame instead of
// stalling the acquisition loop. Sequence numbers make losses visible.
namespace stream_mocap {
class Frame {
  std::string bytes;
  template<class T> void append(T value) {
    bytes.append(reinterpret_cast<const char*>(&value), sizeof(value));
  }
public:
  template<class Bodies>
  void pack(uint64_t sequence, int64_t stamp_ns, const Bodies& bodies) {
    bytes.clear();
    append(sequence);
    append(stamp_ns);
    for (const auto& item : bodies) {
      const auto& body = item.second;
      const auto& name = body.name();
      append<uint32_t>(name.size());
      bytes.append(name);
      const auto& p = body.position();
      const auto& q = body.rotation();
      for (double value : {p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w()})
        append(value);
    }
  }
  // The dedicated marker socket carries the same header and packed XYZ floats.
  template<class Points>
  void pack_cloud(uint64_t sequence, int64_t stamp_ns, const Points& points) {
    bytes.clear();
    append(sequence);
    append(stamp_ns);
    if (points.size())
      bytes.append(reinterpret_cast<const char*>(points.data()), points.size()*sizeof(float));
  }
  bool send_to(int fd) const {
    return ::send(fd, bytes.data(), bytes.size(), MSG_DONTWAIT | MSG_NOSIGNAL)
        == static_cast<ssize_t>(bytes.size());
  }
};
}
