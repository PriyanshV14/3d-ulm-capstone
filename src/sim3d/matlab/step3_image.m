function img = step3_image(S, cfg, rf_bub, noise_scale, seed)
% STEP3_IMAGE  Beamform one plane: bubble RF (optional) + band-limited RF noise, compounded over angles.
%   rf_bub       1 x n_angles RFSignals from transducer.tx_rx_angles, or [] for a noise-only plane
%   noise_scale  standard deviation of the white RF noise before band-limiting (0 = no noise)
%   seed         integer, makes the noise reproducible
% Returns a complex [Nx, Nz] image (sum over angles of the Hilbert-beamformed images).
img = zeros(cfg.Nx, cfg.Nz);
if noise_scale > 0
    rng(seed);
end
for ia = 1:S.n_angles
    if noise_scale > 0
        nz = RFSignals(noise_scale * randn(S.n_elem, S.noise_n), S.noise_t0, S.fs);
        % band-limit the noise with the receive impulse response of the probe
        nz = nz.conv(S.transducer.rx_aperture.impulse_response.signal, 'same');
        if isempty(rf_bub)
            rf = nz;
        else
            rf = nz + rf_bub(ia);
        end
    else
        rf = rf_bub(ia);
    end
    img = img + beamform(rf.hilbert(), [cfg.Nx, cfg.Nz], S.delay{ia}, S.chanel{ia});
end
end
