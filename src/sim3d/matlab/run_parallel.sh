#!/bin/bash
# Linux/macOS version:  ./run_parallel.sh 4
N=${1:-4}
cd "$(dirname "$0")"
for i in $(seq 1 $N); do
  matlab -nodesktop -nosplash -logfile worker$i.log -batch "step3_worker($i,$N)" > /dev/null 2>&1 &
done
echo "Started $N MATLAB workers; see worker*.log"
wait
