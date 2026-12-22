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
