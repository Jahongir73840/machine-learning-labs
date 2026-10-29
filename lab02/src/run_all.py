"""Run the whole of Lab 2: versions, sanity/gradient checks, training, timing."""
import print_versions
import sanity_checks
import timing
import train

if __name__ == "__main__":
    print_versions.main()
    sanity_checks.main()
    train.main()
    timing.main()
