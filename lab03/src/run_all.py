"""Run the whole of Lab 3: versions, cost measurement, training, plots."""
import cost
import plots
import print_versions
import train

if __name__ == "__main__":
    print_versions.main()
    cost.main()
    train.main()
    plots.main()
