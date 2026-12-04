function step3_run_parallel(n)
% STEP3_RUN_PARALLEL(n)  Run n workers inside ONE MATLAB session. Needs the Parallel Computing Toolbox.
% (If you do not have it, use run_parallel.bat instead.)  Each worker has its own Field II state.
%   step3_run_parallel(4)
if nargin < 1, n = 4; end
here = pwd;
pool = gcp('nocreate');
if ~isempty(pool) && pool.NumWorkers ~= n, delete(pool); pool = []; end
if isempty(pool), parpool('local', n); end
spmd
    cd(here);
    addpath(here);
    step3_worker(labindex, numlabs);
end
end
