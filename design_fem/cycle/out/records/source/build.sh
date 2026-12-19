set -e
clang++ -std=c++17 -O3 -ffp-contract=fast -mcpu=native -dynamiclib -o native.dylib native.cpp -framework Accelerate
clang++ -std=c++17 -O3 -ffp-contract=fast -mcpu=native -dynamiclib -o eiglib.dylib eiglib.cpp -framework Accelerate
clang++ -std=c++17 -O3 toolpath.cpp -o toolpath
clang++ -std=c++17 -O3 backing.cpp -o backing
