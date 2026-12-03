"""
This module provides functions for calculation of spectral densities
and for whitening.

Several implementation details are derived from the scipy csd and welch
implementations. For more info, see

https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html

and

https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.csd.html
"""

from functools import lru_cache

import torch
from jaxtyping import Float
from torch import Tensor

from .types import (
    ASDTensor,
    FrequencySeries1to3d,
    SpectrumTensor,
    TimeSeries1to3d,
    TimeSeries3d,
    WhitenedTimeSeries3d,
)


@lru_cache(maxsize=64)
def _median_bias(n: int) -> float:
    bias = 1.0
    for k in range(1, (n - 1) // 2 + 1):
        bias += 1.0 / (2 * k + 1) - 1.0 / (2 * k)
    return bias


def median(x: Float[Tensor, "... size"], axis: int) -> Float[Tensor, "..."]:
    """
    Implements a median calculation that matches numpy's
    behavior for an even number of elements and includes
    the same bias correction used by
    `scipy's implementation <https://github.com/scipy/scipy/blob/main/scipy/signal/_spectral_py.py#L2066>`_.
    """  # noqa: E501
    return torch.quantile(x, q=0.5, dim=axis) / _median_bias(x.shape[axis])


def _validate_shapes(x: Tensor, nperseg: int, y: Tensor | None = None) -> None:
    if x.shape[-1] < nperseg:
        raise ValueError(
            f"Number of samples {x.shape[-1]} in input x is insufficient "
            f"for number of fft samples {nperseg}"
        )
    elif x.ndim > 3:
        raise ValueError(
            f"Can't compute spectral density on tensor with shape {x.shape}"
        )

    if y is None:
        return

    # acceptable combinations of shapes:
    # x: time, y: time
    # x: channel x time, y: time OR channel x time
    # x: batch x channel x time, y: batch x channel x time OR batch x time
    if x.shape[-1] != y.shape[-1]:
        raise ValueError(
            "Time dimensions of x and y tensors must "
            f"be the same, found {x.shape[-1]} and {y.shape[-1]}"
        )
    elif x.ndim == 1 and not y.ndim == 1:
        raise ValueError(
            "Can't compute cross spectral density of "
            f"1D tensor x with {y.ndim}D tensor y"
        )
    elif x.ndim > 1 and y.ndim == x.ndim:
        if not y.shape == x.shape:
            raise ValueError(
                "If x and y tensors have the same number "
                "of dimensions, shapes must fully match. "
                f"Found shapes {x.shape} and {y.shape}"
            )
    elif x.ndim > 1 and y.ndim != (x.ndim - 1):
        raise ValueError(
            "Can't compute cross spectral density of "
            f"tensors with shapes {x.shape} and {y.shape}"
        )
    elif x.ndim > 2 and y.shape[0] != x.shape[0]:
        raise ValueError(
            "If x is a 3D tensor and y is a 2D tensor, "
            "0th batch dimensions must match, but found "
            f"values {x.shape[0]} and {y.shape[0]}"
        )


def fast_spectral_density(
    x: TimeSeries1to3d,
    nperseg: int,
    nstride: int,
    window: Float[Tensor, " {nperseg}"],
    scale: float | Float[Tensor, ""],
    average: str = "median",
    y: TimeSeries1to3d | Float[Tensor, "batch time"] | None = None,
) -> SpectrumTensor:
    """
    Compute the amplitude spectral density of a multichannel
    timeseries or a batch of multichannel timeseries, or
    the cross power spectral density of two such timeseries.
    This implementation is non-exact for the two lowest
    frequency bins, since it implements centering using the
    mean for the entire timeseries rather than on a per-
    window basis. The benefit of this is a faster implementation,
    which might be beneficial for cases where the lowest
    frequency components are going to be discarded anyway.

    Args:
        x:
            The timeseries tensor whose amplitude spectral density
            to compute, or for cross spectral density the
            timeseries whose fft will be conjugated. Can have
            shape ``(batch_size, num_channels, length * sample_rate)``,
            ``(num_channels, length * sample_rate)``, or
            ``(length * sample_rate)``.
        nperseg:
            Number of samples included in each FFT window
        nstride:
            Stride between FFT windows
        window:
            Window array to multiply by each FFT window before
            FFT computation. Should have length ``nperseg``.
        scale:
            Scale factor to multiply the FFT'd data by, related to
            desired units for output tensor (e.g. letting this equal
            ``1 / (sample_rate * (window**2).sum())`` will give an
            amplitude spectral density in units of
            :math:`\\text{Hz}^{-1/2}`, and a cross spectral density in
            units of :math:`\\text{Hz}^{-1}`.
        average:
            How to aggregate the contributions of each FFT window to
            the spectral density. Allowed options are ``'mean'`` and
            ``'median'``.
        y:
            Timeseries tensor to compute cross spectral density
            with ``x``. If left as ``None``, ``x``'s amplitude spectral
            density will be returned. Otherwise, if ``x`` is 1D,
            ``y`` must also be 1D. If ``x`` is 2D, the assumption
            is that this represents a single multi-channel timeseries,
            and ``y`` must be either 2D or 1D. In the former case,
            the cross-spectral densities of each channel will be
            computed individually, so ``y`` must have the same shape as ``x``.
            Otherwise, this will compute the CSD of each of ``x``'s channels
            with ``y``. If ``x`` is 3D, this will be assumed to be a batch
            of multi-channel timeseries. In this case, ``y`` can either
            be 3D, in which case each channel of each batch element will
            have its CSD calculated or 2D, which has two different options.
            If ``y``'s 0th dimension matches ``x``'s 0th dimension, it will
            be assumed that ``y`` represents a batch of 1D timeseries, and
            for each batch element this timeseries will have its CSD with
            each channel of the corresponding batch element of ``x``
            calculated. Otherwise, it sill be assumed that ``y`` represents
            a single multi-channel timeseries, in which case each channel
            of ``y`` will have its CSD calculated with the corresponding
            channel in ``x`` across _all_ of ``x``'s batch elements.
    Returns:
        Tensor of amplitude spectral densities of ``x``, or, if ``y`` is
        given, the complex cross spectral density of ``x`` with ``y``.
        Unlike the amplitude spectral density, the cross spectral
        density is not square-rooted.
    """

    _validate_shapes(x, nperseg, y)

    # Set data to double precision to avoid values
    # going to zero
    x = x.double()

    if x.ndim > 2:
        # stft only works on 2D input, so roll the
        # channel dimension out along the batch
        batch_size = x.shape[0]
        num_channels = x.shape[1]
        x = x.reshape(-1, x.shape[-1])

        if y is not None and y.ndim == 3:
            # do the same thing for y if necessary
            y = y.reshape(-1, x.shape[-1])
    else:
        # this is just a multichannel timeseries, so
        # we can ignore batch reshapes later
        batch_size = None

    x = x - x.mean(axis=-1, keepdims=True)
    fft = torch.stft(
        x,
        n_fft=nperseg,
        hop_length=nstride,
        window=window,
        normalized=False,
        center=False,
        return_complex=True,
    )

    other = fft
    if y is not None:
        y = y - y.mean(axis=-1, keepdims=True)
        y_fft = torch.stft(
            y,
            n_fft=nperseg,
            hop_length=nstride,
            window=window,
            normalized=False,
            center=False,
            return_complex=True,
        )
        if batch_size is not None and fft.shape[0] != y_fft.shape[0]:
            # x is batched but y is not batched, so expand x's 0th
            # dimension back out so that we can multiply these arrays
            nfreq = nperseg // 2 + 1
            fft = fft.reshape(batch_size, num_channels, nfreq, -1)
            y_fft = y_fft[:, None]
        other = y_fft

    fft = torch.conj(fft) * other
    if y is None:
        fft = fft.real

    # some overly complex logic to find the frequency dimension
    # to apply this inscrutable signal processing step of
    # multiplying the non-edge frequency bins by 2
    # TODO: move this after aggregation since it won't affect
    # output value, and we have one less axis to do it over?
    stop = None if nperseg % 2 else -1
    if x.ndim == 1:
        fft[1:stop] *= 2
    elif fft.ndim < 4:
        fft[:, 1:stop] *= 2
    else:
        fft[:, :, 1:stop] *= 2
    fft *= scale

    if average == "mean":
        fft = fft.mean(axis=-1)
    else:
        # if this is a cross spectral density, fft will
        # be complex and so we'll compute the median along
        # both axes
        if y is not None:
            real_median = median(fft.real, -1)
            imag_median = 1j * median(fft.imag, -1)
            fft = real_median + imag_median
        else:
            fft = median(fft, -1)

    if fft.ndim == 2 and batch_size is not None:
        # if we still haven't expanded the batch dimension
        # back out, do so now
        fft = fft.reshape(batch_size, num_channels, -1)
    # CSD is complex so don't take sqrt in that case
    return torch.sqrt(fft).float() if y is None else fft


def spectral_density(
    x: TimeSeries1to3d,
    nperseg: int,
    nstride: int,
    window: Float[Tensor, " {nperseg}"],
    scale: float | Float[Tensor, ""],
    average: str = "median",
) -> FrequencySeries1to3d:
    """
    Compute the amplitude spectral density of a multichannel
    timeseries or a batch of multichannel timeseries.
    This implementation is exact for all frequency bins, but
    slower than the fast implementation.

    Args:
        x:
            The timeseries tensor whose amplitude spectral density
            to compute. Can have
            shape ``(batch_size, num_channels, length * sample_rate)``,
            ``(num_channels, length * sample_rate)``, or
            ``(length * sample_rate)``.
        nperseg:
            Number of samples included in each FFT window
        nstride:
            Stride between FFT windows
        window:
            Window array to multiply by each FFT window before
            FFT computation. Should have length ``nperseg``.
        scale:
            Scale factor to multiply the FFT'd data by, related to
            desired units for output tensor (e.g. letting this equal
            ``1 / (sample_rate * (window**2).sum())`` will give output
            units of :math:`\\text{Hz}^{-1/2}`.
        average:
            How to aggregate the contributions of each FFT window to
            the spectral density. Allowed options are ``'mean'`` and
            ``'median'``.
    """

    _validate_shapes(x, nperseg)

    # Set data to double precision to avoid values
    # going to zero
    x = x.double()

    # for non-fast implementation, we need to unfold
    # the tensor along the time dimension ourselves
    # to detrend each segment individually, so start
    # by converting x to a 4D tensor so we can use
    # torch's Unfold op
    if x.ndim == 1:
        reshape = []
        x = x[None, None, None, :]
    elif x.ndim == 2:
        reshape = [len(x)]
        x = x[None, :, None, :]
    elif x.ndim == 3:
        reshape = list(x.shape[:-1])
        x = x[:, :, None, :]

    # calculate the number of segments and trim x along
    # the time dimensions so that we can unfold it exactly
    num_segments = (x.shape[-1] - nperseg) // nstride + 1
    stop = (num_segments - 1) * nstride + nperseg
    x = x[..., :stop]

    # unfold x into overlapping segments and detrend and window
    # each one individually before computing the rfft. Unfold
    # will produce a batch x (num_channels * num_segments) x nperseg
    # shaped tensor
    unfold_op = torch.nn.Unfold((1, num_segments), dilation=(1, nstride))
    x = unfold_op(x)
    x = x - x.mean(axis=-1, keepdims=True)
    x *= window

    # after the fft, we'll have a
    # batch x (num_channels * num_segments) x nfreq
    # sized tensor
    fft = torch.fft.rfft(x, axis=-1).abs() ** 2

    if nperseg % 2:
        fft[..., 1:] *= 2
    else:
        fft[..., 1:-1] *= 2
    fft *= scale

    # unfold the batch and channel dimensions back
    # out if there were any to begin with, putting
    # the segment dimension as the second to last
    reshape += [num_segments, -1]
    fft = fft.reshape(*reshape)

    if average == "mean":
        return torch.sqrt(fft.mean(axis=-2)).float()
    else:
        return torch.sqrt(median(fft, -2)).float()


def truncate_inverse_amplitude_spectrum(
    asd: ASDTensor,
    fduration: Float[Tensor, " window"] | float,
    sample_rate: float,
    highpass: float | None = None,
    lowpass: float | None = None,
) -> ASDTensor:
    """
    Truncate the length of the time domain response
    of a whitening filter built using the specified
    ``asd`` so that it has maximum length ``fduration``
    seconds. This is meant to mitigate the impact
    of sharp features in the background ASD causing
    time domain responses longer than the segments
    to which the whitening filter will be applied.

    Implementation details adapted from
    `here <https://github.com/vivinousi/gw-detection-deep-learning/blob/203966cc2ee47c32c292be000fb009a16824b7d9/modules/whiten.py#L8>`_.

    Args:
        asd:
            The one-sided amplitude spectral density used
            to construct a whitening filter.
        fduration:
            Desired length in seconds of the time domain
            response of a whitening filter built using
            this ASD, or a window of this length to taper
            the edges of the time domain response of the
            filter. If passed as a float, a Hann window
            of this length will be used.
        sample_rate:
            Rate at which the time domain data to which
            the whitening filter will be applied has been
            sampled.
        highpass:
            If specified, will zero out the frequency response
            of all frequencies below this value in Hz. If left
            as ``None``, no highpass filtering will be applied.
        lowpass:
            If specified, will zero out the frequency response
            of all frequencies above this value in Hz. If left
            as ``None``, no lowpass filtering will be applied.
    Returns:
        The ASD with its time domain response truncated
            to ``fduration`` and any filtered frequencies
            tapered.
    """  # noqa: E501

    num_freqs = asd.size(-1)
    N = (num_freqs - 1) * 2

    # use the inverse of the ASD as the
    # impulse response function
    inv_asd = 1 / asd

    # zero out frequencies if we want the filter
    # to perform highpass/lowpass filtering
    df = sample_rate / N
    if highpass is not None:
        idx = int(highpass / df)
        inv_asd[:, :, :idx] = 0
    if lowpass is not None:
        idx = int(lowpass / df)
        inv_asd[:, :, idx:] = 0

    if inv_asd.size(-1) % 2:
        inv_asd[:, :, -1] = 0

    # now convert to time domain representation
    q = torch.fft.irfft(inv_asd, n=N, norm="forward", dim=-1)

    # taper the edges of the TD filter
    if isinstance(fduration, Tensor):
        pad = fduration.size(-1) // 2
        window = fduration
    else:
        pad = int(fduration * sample_rate / 2)
        window = torch.hann_window(2 * pad, dtype=q.dtype, device=q.device)

    # 0 out anything else between the tapering regions
    q[:, :, :pad] *= window[-pad:]
    q[:, :, -pad:] *= window[:pad]
    if 2 * pad < q.size(-1):
        q[:, :, pad : q.size(-1) - pad] = 0

    # convert back to the frequency domain to build the truncated ASD
    inv_asd = torch.fft.rfft(q, n=N, norm="forward", dim=-1)
    return 1 / (inv_asd.abs() * 2**0.5)


def minimum_phase_whitening_filter(
    asd: ASDTensor,
    n_fft: int | None = None,
    validate: bool = True,
) -> Tensor:
    """Construct a causal, minimum-phase whitening filter.

    The filter is obtained by spectral factorization of the inverse
    amplitude spectral density using a folded real cepstrum. Its one-sided
    frequency response has magnitude ``1 / asd``, while its phase minimizes
    the delay of the corresponding impulse response.

    Args:
        asd:
            A strictly positive, finite one-sided amplitude spectral density.
            Any leading dimensions are treated as batch dimensions.
            Use double precision for unscaled physical ASDs whose values may
            fall below the representable range of ``torch.float32``.
        n_fft:
            Length of the desired impulse response. If omitted, an even
            length of ``2 * (asd.size(-1) - 1)`` is inferred.
        validate:
            If ``True``, verify that all ASD values are finite and positive.
            Disable only when these properties are guaranteed by the caller,
            since validating a GPU tensor synchronizes with the host.

    Returns:
        A real-valued impulse response with the same leading dimensions as
            ``asd`` and length ``n_fft``.

    Raises:
        ValueError:
            If the ASD shape is inconsistent with ``n_fft``, or, when
            ``validate`` is ``True``, if it contains a non-finite or
            non-positive value.

    Notes:
        The folded-cepstrum construction follows the
        `zlw MPWhiteningFilter implementation`_ at commit ``b81871cd``.

        .. _zlw MPWhiteningFilter implementation:
            https://git.ligo.org/james.kennington/zlw/-/blob/b81871cdea5769bfb0a3b4ea57debbf6170d0c64/src/zlw/kernels.py
    """
    if asd.ndim == 0:
        raise ValueError("ASD must have a frequency dimension")
    if asd.size(-1) < 2:
        raise ValueError("ASD must contain at least two frequency bins")
    if n_fft is None:
        n_fft = 2 * (asd.size(-1) - 1)
    if n_fft < 2 or asd.size(-1) != n_fft // 2 + 1:
        raise ValueError(
            "ASD length must equal n_fft // 2 + 1, but found "
            f"{asd.size(-1)} bins for n_fft={n_fft}"
        )
    if not torch.is_floating_point(asd):
        raise ValueError("ASD must be a floating-point tensor")
    if validate:
        if not bool(torch.isfinite(asd).all()):
            raise ValueError("ASD must contain only finite values")
        if not bool((asd > 0).all()):
            raise ValueError("ASD must contain only positive values")

    log_amplitude = -torch.log(asd)
    cepstrum = torch.fft.irfft(log_amplitude, n=n_fft, dim=-1)
    midpoint = n_fft // 2
    if n_fft % 2 == 0:
        folded = torch.cat(
            (
                cepstrum[..., :1],
                2 * cepstrum[..., 1:midpoint],
                cepstrum[..., midpoint : midpoint + 1],
                torch.zeros_like(cepstrum[..., midpoint + 1 :]),
            ),
            dim=-1,
        )
    else:
        folded = torch.cat(
            (
                cepstrum[..., :1],
                2 * cepstrum[..., 1 : midpoint + 1],
                torch.zeros_like(cepstrum[..., midpoint + 1 :]),
            ),
            dim=-1,
        )

    response = torch.exp(torch.fft.rfft(folded, n=n_fft, dim=-1))
    return torch.fft.irfft(response, n=n_fft, dim=-1)


def normalize_by_asd(
    X: TimeSeries3d,
    asd: ASDTensor,
    sample_rate: float,
    pad: int,
    crop: bool = True,
):
    # compute the FFT of the section we want to whiten
    # and divide it by the ASD of the background section.
    # If any background bin hit inf, set the corresponding bin to 0
    X = X - X.mean(-1, keepdims=True)
    X_tilde = torch.fft.rfft(X, norm="forward", dim=-1)
    X_tilde = X_tilde * torch.nan_to_num(1 / asd)

    # convert back to the time domain and normalize
    # TODO: what's this normalization factor?
    X = torch.fft.irfft(X_tilde, n=X.shape[-1], norm="forward", dim=-1)
    X = X / sample_rate**0.5

    # slice off corrupted data at edges of kernel
    if crop:
        X = X[:, :, pad:-pad]
    return X


def whiten(
    X: TimeSeries3d,
    asd: ASDTensor,
    fduration: Float[Tensor, " window"] | float,
    sample_rate: float,
    highpass: float | None = None,
    lowpass: float | None = None,
    crop: bool = True,
) -> WhitenedTimeSeries3d:
    """
    Whiten a batch of timeseries using the specified
    background one-sided amplitude spectral densities (ASDs),
    modified to have the desired time domain response length
    ``fduration`` and possibly to highpass/lowpass filter.

    Args:
        X:
            batch of multichannel timeseries to whiten
        asd:
            ASDs used to whiten the data. The frequency
            response of the whitening filter will be roughly
            the inverse of this ASD, ensuring that data from
            the same distribution will have approximately uniform
            power after whitening.
            If 2D, each batch element in ``X`` will be whitened
            using the same ASDs. If 3D, each batch element will
            be whitened by the ASDs contained along the 0th
            dimension of ``asd``, and so the first two dimensions
            of ``X`` and ``asd`` should match.
        fduration:
            Desired length in seconds of the time domain
            response of a whitening filter built using
            this ASD, or a window of this length to taper
            the edges of the time domain response of the
            filter. If passed as a float, a Hann window
            of this length will be used. Moreover, half of
            this length will be removed from each edge of
            the whitened timeseries to account for filter
            settle-in time.
        sample_rate:
            Rate at which the data in ``X`` has been sampled
        highpass:
            The frequency in Hz at which to highpass filter
            the data, setting the frequency response in the
            whitening filter to 0. If left as ``None``, no
            highpass filtering will be applied.
        lowpass:
            The frequency in Hz at which to lowpass filter
            the data, setting the frequency response in the
            whitening filter to 0. If left as ``None``, no
            lowpass filtering will be applied.
        crop:
            If ``True``, crop ``fduration / 2`` seconds of data
            from both sides of the time dimension to remove the
            corruption from the filter. If ``False``, return the
            full timeseries.
    Returns:
        Batch of whitened multichannel timeseries with ``fduration / 2``
            seconds optionally trimmed from each side.
    """

    # figure out how much data we'll need to slice
    # off after whitening
    if isinstance(fduration, Tensor):
        pad = fduration.size(-1) // 2
    else:
        pad = int(fduration * sample_rate / 2)

    N = X.size(-1)
    if N <= (2 * pad):
        raise ValueError(
            f"Not enough timeseries samples {N} for number of "
            f"padded samples {2 * pad}"
        )

    # normalize the number of expected dimensions in the ASD
    while asd.ndim < 3:
        asd = asd[None]

    # possibly interpolate our ASD to match the number
    # of frequency bins we expect to get from X
    num_freqs = N // 2 + 1
    if asd.size(-1) != num_freqs:
        # TODO: does there need to be any rescaling to
        # keep the integral of the ASD constant?
        asd = torch.nn.functional.interpolate(
            asd, size=(num_freqs,), mode="linear"
        )

    # truncate it to have the desired
    # time domain response length
    asd = truncate_inverse_amplitude_spectrum(
        asd,
        fduration,
        sample_rate,
        highpass,
        lowpass,
    )

    return normalize_by_asd(X, asd, sample_rate, pad, crop)
