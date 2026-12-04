% STEP3_CALIBRATE_NOISE  Run ONCE before the main simulation (a few minutes).
% Sets the RF noise level so that the bubble-to-noise ratio matches the real ULTRA-SR net_003 data:
%   median bubble peak / noise rms = cfg.target_amp_over_noise (4.6), measured on net_003.
% Also reports how spread-out the BUFF bubble brightness is (net_003: log-normal spread 0.63).
clear all; close all; clc;   % MUST be first: frees the old Field II transducer before field_init restarts Field II
cfg = step3_config();
S = step3_setup(cfg);
if ~exist(cfg.out_dir, 'dir'), mkdir(cfg.out_dir); end

%% 1) noise level for unit RF noise
K = 5; r2 = zeros(K, 1);
for k = 1:K
    n = step3_image(S, cfg, [], 1.0, 1000 + k);
    r2(k) = mean(abs(n(:)).^2);
end
noise_rms_unit = sqrt(mean(r2));
fprintf('noise rms of the compounded image for unit RF noise: %.4g\n', noise_rms_unit);

%% 2) peak amplitude of single bubbles at the middle of a plane (y = 0), depth 21 mm, no noise
nb = 16;
rng(cfg.bubble_seed);
gen  = SonovueScattererSource(Box(), 1);
bl   = gen.generate(nb, zeros(nb, 3));
bubs = bl.bub;
xs   = linspace(-6e-3, 8e-3, nb);
peaks = zeros(nb, 1);
for i = 1:nb
    bsc = BubbleScatterers([xs(i), 0, 21e-3], bubs(i));
    rf  = S.transducer.tx_rx_angles(bsc, cfg.angles);
    img = step3_image(S, cfg, rf, 0, 0);
    peaks(i) = max(abs(img(:)));
    fprintf('  bubble %2d  R0 = %.2f um  peak = %.4g\n', i, bubs(i).R_0*1e6, peaks(i));
end
peak_med   = median(peaks);
log_spread = std(log(peaks));

%% 3) noise scale
noise_scale = peak_med / (cfg.target_amp_over_noise * noise_rms_unit);
noise_rms   = noise_scale * noise_rms_unit;     % rms of the final noise in the compounded image
fprintf('\nmedian bubble peak            : %.4g\n', peak_med);
fprintf('log-spread of bubble peaks    : %.2f   (net_003 data: 0.63)\n', log_spread);
fprintf('RF noise std to use           : %.4g\n', noise_scale);
fprintf('resulting noise rms (image)   : %.4g  -> bubble/noise = %.2f\n', noise_rms, peak_med/noise_rms);
save(fullfile(cfg.out_dir, 'noise_cal.mat'), 'noise_scale', 'noise_rms', 'noise_rms_unit', 'peaks', 'peak_med', 'log_spread');
