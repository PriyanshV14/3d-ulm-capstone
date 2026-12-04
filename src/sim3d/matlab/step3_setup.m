function S = step3_setup(cfg)
% STEP3_SETUP  Initialise BUFF + Field II, build the transducer and the beamforming tables.
% NOTE: start the calling script with `clear all` - an old transducer left in the workspace gets
% destroyed later and frees the apertures of the new one ("This aperture has been freed").
addpath(genpath(cfg.buff_path));
addpath(cfg.fieldii_path);
field_init(0);
set_sampling(GlobalConfig().fs);

S.fs    = GlobalConfig().fs;
S.space = Box([0, 0, 25*mm], [40*mm, 5*mm, 40*mm], [0, 0, 0]);   % only used to set the transmit level
S.transducer = L11_4V();
S.transducer.set_MI(cfg.MI, S.space.center);

% image grid of ONE plane (x fastest, as in cross_tube.m: reshape to [Nx, Nz])
S.x = cfg.x0 + cfg.dx * (0:cfg.Nx-1);
S.z = cfg.z0 + cfg.dx * (0:cfg.Nz-1);
[X, Z] = ndgrid(S.x, S.z);
S.coords = [X(:), zeros(numel(X), 1), Z(:)];
S.y = linspace(-cfg.y_half, cfg.y_half, round(2*cfg.y_half/cfg.dy) + 1);

% beamforming delays / channels for every steering angle
S.n_angles = numel(cfg.angles);
S.delay  = cell(S.n_angles, 1);
S.chanel = cell(S.n_angles, 1);
for ia = 1:S.n_angles
    [S.delay{ia}, S.chanel{ia}] = beamform_delays(S.transducer, S.coords, -cfg.angles(ia), 0);
end

% time window that the noise has to cover (all echoes from the image grid arrive inside it)
tmin = min(cellfun(@(d) min(d(:)), S.delay));
tmax = max(cellfun(@(d) max(d(:)), S.delay));
S.noise_t0 = tmin - 2e-6;
S.noise_n  = ceil((tmax - tmin + 4e-6) * S.fs);
S.n_elem   = S.transducer.rx_aperture.n_elements;
fprintf('setup: image %d x %d px, %d planes (y = %.1f..%.1f mm), %d angles, noise window %d samples\n', ...
    cfg.Nx, cfg.Nz, numel(S.y), S.y(1)*1e3, S.y(end)*1e3, S.n_angles, S.noise_n);
end
