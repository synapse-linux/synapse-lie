// SPDX-License-Identifier: MIT
// Link proof only. This executable is not run by the preparation script.
extern "C" const void* lie_qualify_hcu_function(unsigned, bool);
int main() { return lie_qualify_hcu_function(0, false) &&
                    lie_qualify_hcu_function(1, false) ? 0 : 1; }
