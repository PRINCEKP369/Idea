function y = TwoPassMean(x, window)

% x      : input 1xN signal
% window : smoothing window length (odd number recommended)

if nargin < 2
    window = 5; % default window size
end

% Create averaging kernel
h = ones(1,window)/window;

% First pass smoothing
y1 = conv(x, h, 'same');

% Second pass smoothing
y = conv(y1, h, 'same');

end