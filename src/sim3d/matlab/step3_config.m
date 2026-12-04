function cfg = step3_config()
% STEP3_CONFIG  All settings for the BUFF / Field II multi-plane 3D simulation.
% Edit this file only. Run the scripts from the folder that contains cross_tube.m
% (that folder already has GlobalConfig.m).

%% Paths (same relative paths as in cross_tube.m)
cfg.buff_path    = '../../buff';
cfg.fieldii_path = '../../third_party/Field_II_ver_3_30_windows';

%% Inputs from step 1 (ground truth)
cfg.gt_csv      = 'step1/gt_tracks.csv';     % f_id (0-based), bubble_id (0-based), x, y, z, ...
cfg.params_json = 'step1/params.json';       % frame_rate_hz, nframes

%% Output
cfg.out_dir = 'step3_out';

%% Which frames to simulate (0-based). Start small, e.g. 0:4, to see the speed.
cfg.frames    = 0:499;
cfg.overwrite = false;        % false = skip frames whose file already exists (lets you resume / run several MATLABs)

%% Acquisition (same as cross_tube.m)
cfg.angles = linspace(-6, 6, 3);   % plane-wave steering angles [deg] (the 2D ULTRA-SR data used 3 angles)
cfg.MI     = 0.05;                 % mechanical index at the middle of the phantom

%% Stack of planes along y (elevation). The L11-4V is translated in y between planes,
%  which is the same as shifting the bubbles by -y_k.
cfg.y_half = 3.0e-3;               % planes cover -y_half ... +y_half  [m]
cfg.dy     = 0.3e-3;               % spacing between planes [m]  -> 21 planes. Smaller = better y sampling, slower.
cfg.cull   = 1.5e-3;               % a bubble is only simulated in planes closer than this [m] (beam is ~1 mm wide)

%% Image grid (same pixel grid as the 2D ULTRA-SR data, cropped around the vessel)
cfg.dx = 20e-3/511;                % 39.14 um  (x: -10..10 mm in 512 px)
cfg.x0 = -9.647749e-3;  cfg.Nx = 503;
cfg.z0 = 17.358132e-3;  cfg.Nz = 180;

%% Noise (calibrated by step3_calibrate_noise.m)
cfg.target_amp_over_noise = 4.6;   % median bubble peak / noise rms, measured on net_003
cfg.noise_seed  = 1;
cfg.bubble_seed = 1;
end
