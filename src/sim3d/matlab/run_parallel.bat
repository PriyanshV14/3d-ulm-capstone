@echo off
rem Starts N separate MATLAB sessions, each simulating its own share of the frames.
rem   run_parallel.bat 4
rem Each session needs about 3-4 GB of RAM. Progress of all workers: worker_progress.txt (also shown in each MATLAB window).
rem Stop everything: close the MATLAB windows (or Task Manager). Start again later: finished frames are skipped.
cd /d "%~dp0"
set N=%1
if "%N%"=="" set N=4
for /L %%i in (1,1,%N%) do (
    start "ULM worker %%i" matlab -sd "%CD%" -batch "step3_worker(%%i,%N%)"
)
echo Started %N% MATLAB workers. Watch worker_progress.txt for progress.
