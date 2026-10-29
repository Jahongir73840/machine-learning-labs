"""Run the whole of Lab 1: versions, baselines, system measurements."""
import baselines
import measure
import print_versions

if __name__ == "__main__":
    print_versions.main()
    baselines.main()
    measure.main()
