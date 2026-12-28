# Using ssik from C++

The same solvers are also emitted as **zero-runtime-Python, header-only** artifacts — `cpp/gen/<arm>_ik.hpp` — for MoveIt / real-time / any-C++ use where the Python library isn't an option. Each header bakes one robot's geometry and exposes `solve(T)` returning every IK branch, depending only on Eigen:

```cpp
#include "iiwa14_ik.hpp"
namespace arm = ssik::iiwa14_ik;
auto sols = arm::solve(T);          // std::vector<ssik::Solution<arm::DOF>>, all in-limits IK
```

```cmake
find_package(ssik_cpp REQUIRED)
target_link_libraries(my_app PRIVATE ssik::ssik_cpp)   # every <arm>_ik.hpp on the include path
```

The pip wheel carries the `ssik_cpp` solver headers and this CMake package too: pass `-DCMAKE_PREFIX_PATH="$(python -c 'import ssik; print(ssik.get_cmake_dir())')"`, and build the solver input at runtime with `ssik.cpp.joint_data(arm)` ([`cpp/README.md`](https://github.com/personalrobotics/ssik/blob/main/cpp/README.md#use-it-from-the-python-wheel)).

Full guide (install/`find_package`, the bare-`c++` path, the `Solution`/`ArtifactParams` types, `solve_batch`, generating any arm): **[`cpp/README.md`](https://github.com/personalrobotics/ssik/blob/main/cpp/README.md)**. Runnable examples: [`cpp/examples/solve_arm.cpp`](https://github.com/personalrobotics/ssik/blob/main/cpp/examples/solve_arm.cpp) and the standalone downstream project [`cpp/examples/consumer/`](https://github.com/personalrobotics/ssik/blob/main/cpp/examples/consumer/) (built in CI). A MoveIt `KinematicsBase` plugin generator is tracked in [#493](https://github.com/personalrobotics/ssik/issues/493).
