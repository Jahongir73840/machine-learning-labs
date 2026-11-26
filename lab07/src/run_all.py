"""Run the whole of Lab 7: baseline, pruning, latency/size, distillation, efficiency table."""
import baseline
import distill
import distill_seeds
import latency_size
import print_versions
import prune
import summary

if __name__ == "__main__":
    print_versions.main()
    baseline.main()
    prune.main()
    latency_size.main()
    distill.main()
    distill_seeds.main()
    summary.main()
