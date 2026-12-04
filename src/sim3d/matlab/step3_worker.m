function step3_worker(widx, nworkers)
% STEP3_WORKER  Simulate the frames that belong to worker `widx` of `nworkers`
% (frames are dealt out round-robin: worker 1 takes frames 1,1+n,1+2n,..., worker 2 takes 2,2+n,...).
% One MATLAB session = one worker. step3_worker(1,1) does everything in a single session.
% One file per frame is written to cfg.out_dir (frame_0000.mat ...); frames that already exist are skipped,
% so a stopped run can simply be started again.
if nargin < 1, widx = 1; end
if nargin < 2, nworkers = 1; end
tag = sprintf('[worker %d/%d]', widx, nworkers);

cfg = step3_config();
try   % avoid every MATLAB session grabbing all cores
    maxNumCompThreads(max(1, floor(feature('numcores') / nworkers)));
catch
end
if ~isfile(fullfile(cfg.out_dir, 'noise_cal.mat'))
    error('noise_cal.mat not found in %s - run step3_calibrate_noise first.', cfg.out_dir);
end
S = step3_setup(cfg);
cal = load(fullfile(cfg.out_dir, 'noise_cal.mat'));

%% ground truth from step 1
T  = readmatrix(cfg.gt_csv, 'NumHeaderLines', 1);       % f_id, bubble_id, x, y, z, ...
P  = jsondecode(fileread(cfg.params_json));
nbub = max(T(:, 2)) + 1;

%% one physical bubble (radius etc.) per ground-truth bubble id, identical in every worker (same seed)
rng(cfg.bubble_seed);
gen  = SonovueScattererSource(Box(), 1);
bl   = gen.generate(nbub, zeros(nbub, 3));
bubs = bl.bub;

%% grid file for the python loader (written by worker 1 only)
if widx == 1
    x = S.x; y = S.y; z = S.z; angles = cfg.angles; frame_rate_hz = P.frame_rate_hz; %#ok<NASGU>
    save(fullfile(cfg.out_dir, 'grid.mat'), 'x', 'y', 'z', 'angles', 'frame_rate_hz');
end

my_frames = cfg.frames(widx:nworkers:end);
todo = my_frames(~arrayfun(@(ff) isfile(fullfile(cfg.out_dir, sprintf('frame_%04d.mat', ff))), my_frames));
if cfg.overwrite, todo = my_frames; end
say('%s %d frames to do (of %d assigned)\n', tag, numel(todo), numel(my_frames));

Ny = numel(S.y);
t_start = tic; n_done = 0;
for f = todo
    t_frame = tic;
    sel = (T(:, 1) == f);
    pos = T(sel, 3:5);                 % x, y, z of every bubble in this frame
    ids = T(sel, 2) + 1;               % matlab index into bubs
    env = zeros(cfg.Nx, cfg.Nz, Ny, 'single');

    for k = 1:Ny
        near = abs(pos(:, 2) - S.y(k)) <= cfg.cull;
        if any(near)
            p = pos(near, :);
            p(:, 2) = p(:, 2) - S.y(k);                  % probe moved to y_k  ==  bubbles shifted by -y_k
            bsc    = BubbleScatterers(p, bubs(ids(near)));
            rf_bub = S.transducer.tx_rx_angles(bsc, cfg.angles);
        else
            rf_bub = [];
        end
        img = step3_image(S, cfg, rf_bub, cal.noise_scale, cfg.noise_seed*1000003 + f*1009 + k);
        env(:, :, k) = single(abs(img));
    end

    tmp = fullfile(cfg.out_dir, sprintf('frame_%04d.tmp.mat', f));
    save(tmp, 'env', 'f');                                  % write, then rename: a half-written file is never picked up
    movefile(tmp, fullfile(cfg.out_dir, sprintf('frame_%04d.mat', f)));
    n_done = n_done + 1;
    left = numel(todo) - n_done;
    say('%s frame %4d done in %6.1f s (%d bubbles) | mean %.1f s/frame | about %.1f h left for this worker\n', ...
        tag, f, toc(t_frame), sum(sel), toc(t_start)/n_done, toc(t_start)/n_done*left/3600);
end
say('%s finished.\n', tag);
end

function say(varargin)
% print to the console if possible, and always append to worker_progress.txt (in the cross_tube folder)
% (a failing stdout - seen with matlab -batch -logfile - must not kill the simulation)
msg = sprintf(varargin{:});
try, fprintf('%s', msg); catch, end
try
    fid = fopen('worker_progress.txt', 'a');
    if fid > 0, fprintf(fid, '%s', msg); fclose(fid); end
catch, end
end
