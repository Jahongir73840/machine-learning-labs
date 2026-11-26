"""Run the whole of Lab 5: versions, gradient check, make_moons timing, graphs/compile/contiguity."""
import graph_compile
import moons
import print_versions
import verify

if __name__ == "__main__":
    print_versions.main()
    verify.main()
    moons.main()
    graph_compile.main()
