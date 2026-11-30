#!/bin/sh
# Build the PC check and the shared library used by RL/eval_c_policy.py.
set -e
cd "$(dirname "$0")"
mkdir -p build
compiler=${CC:-cc}
library=build/libpolicy.so
shared_flag=-shared
if [ "$(uname -s)" = Darwin ]; then
    library=build/libpolicy.dylib
    shared_flag=-dynamiclib
fi
"$compiler" -std=c99 -O2 -Wall -Wextra -I../../lib/policy -o build/check_policy check_policy.c ../../lib/policy/policy.c -lm
"$compiler" -std=c99 -O2 -Wall -Wextra -fPIC "$shared_flag" -I../../lib/policy -o "$library" ../../lib/policy/policy.c ../../lib/policy/imu_filter.c -lm
./build/check_policy
