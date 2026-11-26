"""Run the whole of Lab 6: versions, profiler, num_workers, then every training study via train.py."""
import sys

import mem_probe
import print_versions
import profile_epoch
import studies
import workers

if __name__ == "__main__":
    print_versions.main()
    profile_epoch.main()
    workers.main()
    mem_probe.main()
    for step in (studies.schedule_study, studies.batch_study, studies.accum_study, studies.resume_study,
                 studies.export_mlflow):
        step()
    sys.exit(0)
