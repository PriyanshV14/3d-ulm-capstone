function step3_view_frame(f)
% STEP3_VIEW_FRAME(f)  Quick look at one simulated frame with the ground truth on top.
%   step3_view_frame(0)
cfg = step3_config();
d   = load(fullfile(cfg.out_dir, sprintf('frame_%04d.mat', f)));
g   = load(fullfile(cfg.out_dir, 'grid.mat'));
cal = load(fullfile(cfg.out_dir, 'noise_cal.mat'));
T   = readmatrix(cfg.gt_csv, 'NumHeaderLines', 1);
gt  = T(T(:, 1) == f, 3:5);
px  = max(0, min(255, 57.3 * log(d.env ./ cal.noise_rms) + 31.6));      % same log compression as the 2D data (calib.json)
planes = round(linspace(1, numel(g.y), 6));
figure('Position', [50 50 1500 700]);
for i = 1:6
    subplot(2, 3, i);
    imagesc(g.x*1e3, g.z*1e3, px(:, :, planes(i))'); axis image; colormap gray; caxis([0 200]); hold on;
    near = abs(gt(:, 2) - g.y(planes(i))) < 0.15e-3*2;
    plot(gt(near, 1)*1e3, gt(near, 3)*1e3, 'ro', 'MarkerSize', 10);
    title(sprintf('frame %d, plane y = %.1f mm (red: ground truth within 0.3 mm)', f, g.y(planes(i))*1e3));
    xlabel('x [mm]'); ylabel('z [mm]');
end
end
