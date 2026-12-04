% STEP3_PROFILE  Where does the time go?  Takes 1-3 minutes. Send me everything it prints.
clear all; close all; clc;   % MUST be first: frees the old Field II transducer before field_init restarts Field II
cfg = step3_config();
S   = step3_setup(cfg);
cal = load(fullfile(cfg.out_dir, 'noise_cal.mat'));
T   = readmatrix(cfg.gt_csv, 'NumHeaderLines', 1);
nbub = max(T(:, 2)) + 1;
rng(cfg.bubble_seed);
gen  = SonovueScattererSource(Box(), 1);
bl   = gen.generate(nbub, zeros(nbub, 3));
bubs = bl.bub;

sel = (T(:, 1) == 0);
pos = T(sel, 3:5);  ids = T(sel, 2) + 1;
cnt = arrayfun(@(yk) sum(abs(pos(:, 2) - yk) <= cfg.cull), S.y);     % bubbles per plane
[~, k] = max(cnt);
near = abs(pos(:, 2) - S.y(k)) <= cfg.cull;
p = pos(near, :);  p(:, 2) = p(:, 2) - S.y(k);
nb = size(p, 1);
fprintf('\nframe 0: %d bubbles; the busiest plane has %d, on average a plane has %.1f bubbles\n', size(pos,1), nb, mean(cnt));
try, fprintf('CPU cores: %d\n', feature('numcores')); catch, end
try, [~, sv] = memory; fprintf('free RAM: %.1f GB\n', sv.PhysicalMemory.Available/1e9); catch, end

% 1) bubble physics + Field II for all bubbles of that plane, all angles
t0 = tic;
bsc = BubbleScatterers(p, bubs(ids(near)));
rf  = S.transducer.tx_rx_angles(bsc, cfg.angles);
t_bub = toc(t0);

% 2) split of that cost: transmit field (Field II) vs bubble ODE, for one bubble
b1 = bubs(ids(find(near, 1)));
t0 = tic; txp = S.transducer.tx_pressure(p(1, :)); t_tx = toc(t0);
t0 = tic; [~, ~, ~] = b1.response(txp.signals);    t_ode = toc(t0);

% 3) noise-only plane (no bubbles): RF noise + 3 beamforms
t0 = tic; img0 = step3_image(S, cfg, [], cal.noise_scale, 1); t_noise = toc(t0);
% 4) plane with bubbles: RF sum + 3 beamforms
t0 = tic; img1 = step3_image(S, cfg, rf, cal.noise_scale, 1); t_full = toc(t0);
% 5) one beamform alone
t0 = tic; tmp = beamform(rf(1).hilbert(), [cfg.Nx, cfg.Nz], S.delay{1}, S.chanel{1}); t_bf = toc(t0);

per_bubble_angle = t_bub / (nb * numel(cfg.angles));
est_bub = sum(cnt) * numel(cfg.angles) * per_bubble_angle;
est_img = numel(S.y) * t_full;
fprintf('\n---- results ----\n');
fprintf('bubble physics: %.1f s for %d bubbles x %d angles = %.2f s per bubble-angle\n', t_bub, nb, numel(cfg.angles), per_bubble_angle);
fprintf('   of which (one bubble, one angle): transmit field %.2f s, bubble ODE %.2f s\n', t_tx, t_ode);
fprintf('noise-only plane: %.1f s;  plane with bubbles (noise + 3 beamforms): %.1f s;  one beamform: %.1f s\n', t_noise, t_full, t_bf);
fprintf('estimated frame time: bubbles %.0f s + images %.0f s = %.0f s   (measured 406 s)\n', est_bub, est_img, est_bub + est_img);
