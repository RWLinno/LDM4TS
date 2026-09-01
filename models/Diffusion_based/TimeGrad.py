from torch.nn.modules import loss
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

from gluonts.core.component import validated

from pts.model import weighted_average
from pts.modules import GaussianDiffusion, DiffusionOutput, MeanScaler, NOPScaler

from .epsilon_theta import EpsilonTheta


class TimeGradTrainingNetwork(nn.Module):
    @validated()
    def __init__(
        self,
        input_size: int,
        num_layers: int,
        num_cells: int,
        cell_type: str,
        history_length: int,
        context_length: int,
        prediction_length: int,
        dropout_rate: float,
        lags_seq: List[int],
        target_dim: int,
        conditioning_length: int,
        diff_steps: int,
        loss_type: str,
        beta_end: float,
        beta_schedule: str,
        residual_layers: int,
        residual_channels: int,
        dilation_cycle_length: int,
        cardinality: List[int] = [1],
        embedding_dimension: int = 1,
        scaling: bool = True,
        **kwargs,
    ) -> None:
        """
        Initializes the TimeGrad Training Network.

        Args:
            input_size (int): Size of the input.
            num_layers (int): Number of RNN layers.
            num_cells (int): Number of cells in each RNN layer.
            cell_type (str): Type of RNN cell ('LSTM' or 'GRU').
            history_length (int): Length of historical data.
            context_length (int): Length of context window.
            prediction_length (int): Length of prediction horizon.
            dropout_rate (float): Dropout rate for RNN.
            lags_seq (List[int]): Sequence of lag indices.
            target_dim (int): Dimension of the target variable.
            conditioning_length (int): Length of conditioning window.
            diff_steps (int): Number of diffusion steps.
            loss_type (str): Type of loss function.
            beta_end (float): End value for beta schedule.
            beta_schedule (str): Type of beta schedule.
            residual_layers (int): Number of residual layers.
            residual_channels (int): Number of residual channels.
            dilation_cycle_length (int): Length of dilation cycle.
            cardinality (List[int], optional): Cardinality of embeddings. Defaults to [1].
            embedding_dimension (int, optional): Dimension of embeddings. Defaults to 1.
            scaling (bool, optional): Whether to apply scaling. Defaults to True.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(**kwargs)
        self.target_dim = target_dim
        self.prediction_length = prediction_length
        self.context_length = context_length
        self.history_length = history_length
        self.scaling = scaling

        assert len(set(lags_seq)) == len(lags_seq), "No duplicated lags allowed!"
        lags_seq.sort()
        self.lags_seq = lags_seq

        self.cell_type = cell_type
        rnn_cls = {"LSTM": nn.LSTM, "GRU": nn.GRU}[cell_type]
        self.rnn = rnn_cls(
            input_size=input_size,
            hidden_size=num_cells,
            num_layers=num_layers,
            dropout=dropout_rate,
            batch_first=True,
        )

        self.denoise_fn = EpsilonTheta(
            target_dim=target_dim,
            cond_length=conditioning_length,
            residual_layers=residual_layers,
            residual_channels=residual_channels,
            dilation_cycle_length=dilation_cycle_length,
        )

        self.diffusion = GaussianDiffusion(
            self.denoise_fn,
            input_size=target_dim,
            diff_steps=diff_steps,
            loss_type=loss_type,
            beta_end=beta_end,
            beta_schedule=beta_schedule,
        )

        self.distr_output = DiffusionOutput(
            self.diffusion, input_size=target_dim, cond_size=conditioning_length
        )

        self.proj_dist_args = self.distr_output.get_args_proj(num_cells)

        self.embed_dim = 1
        self.embed = nn.Embedding(
            num_embeddings=self.target_dim, embedding_dim=self.embed_dim
        )

        if self.scaling:
            self.scaler = MeanScaler(keepdim=True)
        else:
            self.scaler = NOPScaler(keepdim=True)

    @staticmethod
    def get_lagged_subsequences(
        sequence: torch.Tensor,
        sequence_length: int,
        indices: List[int],
        subsequences_length: int = 1,
    ) -> torch.Tensor:
        """
        Returns lagged subsequences of a given sequence.

        Args:
            sequence (torch.Tensor): The sequence from which lagged subsequences should be extracted. Shape: (N, T, C).
            sequence_length (int): Length of sequence in the T (time) dimension.
            indices (List[int]): List of lag indices to be used.
            subsequences_length (int, optional): Length of the subsequences to be extracted. Defaults to 1.

        Returns:
            torch.Tensor: A tensor of shape (N, S, C, I), where S = subsequences_length and I = len(indices),
            containing lagged subsequences.
        """
        assert max(indices) + subsequences_length <= sequence_length, (
            f"Lags cannot go further than history length, found lag "
            f"{max(indices)} while history length is only {sequence_length}"
        )
        assert all(lag_index >= 0 for lag_index in indices), "All lag indices must be non-negative."

        lagged_values = []
        for lag_index in indices:
            begin_index = -lag_index - subsequences_length
            end_index = -lag_index if lag_index > 0 else None
            lagged_values.append(sequence[:, begin_index:end_index, ...].unsqueeze(1))
        return torch.cat(lagged_values, dim=1).permute(0, 2, 3, 1)

    def unroll(
        self,
        lags: torch.Tensor,
        scale: torch.Tensor,
        time_feat: torch.Tensor,
        target_dimension_indicator: torch.Tensor,
        unroll_length: int,
        begin_state: Optional[Union[List[torch.Tensor], torch.Tensor]] = None,
    ) -> Tuple[
        torch.Tensor,
        Union[List[torch.Tensor], torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]:
        """
        Unrolls the RNN over the specified length.

        Args:
            lags (torch.Tensor): Lagged sequences. Shape: (batch_size, sub_seq_len, target_dim, num_lags)
            scale (torch.Tensor): Scaling factors. Shape: (batch_size, 1, target_dim)
            time_feat (torch.Tensor): Time features. Shape: (batch_size, sub_seq_len, num_features)
            target_dimension_indicator (torch.Tensor): Indicator for target dimensions. Shape: (batch_size, target_dim)
            unroll_length (int): Length to unroll the RNN.
            begin_state (Optional[Union[List[torch.Tensor], torch.Tensor]], optional): Initial RNN states. Defaults to None.

        Returns:
            Tuple containing RNN outputs, states, scaled lags, and inputs.
        """
        lags_scaled = lags / scale.unsqueeze(-1)
        input_lags = lags_scaled.reshape(
            (-1, unroll_length, len(self.lags_seq) * self.target_dim)
        )

        index_embeddings = self.embed(target_dimension_indicator)
        repeated_index_embeddings = (
            index_embeddings.unsqueeze(1)
            .expand(-1, unroll_length, -1, -1)
            .reshape((-1, unroll_length, self.target_dim * self.embed_dim))
        )

        inputs = torch.cat((input_lags, repeated_index_embeddings, time_feat), dim=-1)

        outputs, state = self.rnn(inputs, begin_state)

        return outputs, state, lags_scaled, inputs

    def unroll_encoder(
        self,
        past_time_feat: torch.Tensor,
        past_target_cdf: torch.Tensor,
        past_observed_values: torch.Tensor,
        past_is_pad: torch.Tensor,
        future_time_feat: Optional[torch.Tensor],
        future_target_cdf: Optional[torch.Tensor],
        target_dimension_indicator: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        Union[List[torch.Tensor], torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """
        Unrolls the RNN encoder over past and, if present, future data.

        Args:
            past_time_feat (torch.Tensor): Past time features. Shape: (batch_size, history_length, num_features)
            past_target_cdf (torch.Tensor): Past marginal CDF transformed target values. Shape: (batch_size, history_length, target_dim)
            past_observed_values (torch.Tensor): Indicator whether values were observed. Shape: (batch_size, history_length, target_dim)
            past_is_pad (torch.Tensor): Indicator whether past target values have been padded. Shape: (batch_size, history_length)
            future_time_feat (Optional[torch.Tensor]): Future time features. Shape: (batch_size, prediction_length, num_features)
            future_target_cdf (Optional[torch.Tensor]): Future marginal CDF transformed target values. Shape: (batch_size, prediction_length, target_dim)
            target_dimension_indicator (torch.Tensor): Indices of the target dimension. Shape: (batch_size, target_dim)

        Returns:
            Tuple containing RNN outputs, states, scale, scaled lags, and inputs.
        """
        past_observed_values = torch.min(
            past_observed_values, 1 - past_is_pad.unsqueeze(-1)
        )

        if future_time_feat is None or future_target_cdf is None:
            time_feat = past_time_feat[:, -self.context_length :, ...]
            sequence = past_target_cdf
            sequence_length = self.history_length
            subsequences_length = self.context_length
        else:
            time_feat = torch.cat(
                (past_time_feat[:, -self.context_length :, ...], future_time_feat),
                dim=1,
            )
            sequence = torch.cat((past_target_cdf, future_target_cdf), dim=1)
            sequence_length = self.history_length + self.prediction_length
            subsequences_length = self.context_length + self.prediction_length

        lags = self.get_lagged_subsequences(
            sequence=sequence,
            sequence_length=sequence_length,
            indices=self.lags_seq,
            subsequences_length=subsequences_length,
        )

        _, scale = self.scaler(
            past_target_cdf[:, -self.context_length :, ...],
            past_observed_values[:, -self.context_length :, ...],
        )

        outputs, states, lags_scaled, inputs = self.unroll(
            lags=lags,
            scale=scale,
            time_feat=time_feat,
            target_dimension_indicator=target_dimension_indicator,
            unroll_length=subsequences_length,
            begin_state=None,
        )

        return outputs, states, scale, lags_scaled, inputs

    def distr_args(self, rnn_outputs: torch.Tensor):
        """
        Returns the distribution arguments based on RNN outputs.

        Args:
            rnn_outputs (torch.Tensor): Outputs of the unrolled RNN. Shape: (batch_size, seq_len, num_cells)

        Returns:
            torch.Tensor: Distribution arguments.
        """
        (distr_args,) = self.proj_dist_args(rnn_outputs)
        return distr_args

    def forward(
        self,
        target_dimension_indicator: torch.Tensor,
        past_time_feat: torch.Tensor,
        past_target_cdf: torch.Tensor,
        past_observed_values: torch.Tensor,
        past_is_pad: torch.Tensor,
        future_time_feat: torch.Tensor,
        future_target_cdf: torch.Tensor,
        future_observed_values: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Computes the loss for training TimeGrad.

        Args:
            target_dimension_indicator (torch.Tensor): Indices of the target dimension. Shape: (batch_size, target_dim)
            past_time_feat (torch.Tensor): Dynamic features of past time series. Shape: (batch_size, history_length, num_features)
            past_target_cdf (torch.Tensor): Past marginal CDF transformed target values. Shape: (batch_size, history_length, target_dim)
            past_observed_values (torch.Tensor): Indicator whether values were observed. Shape: (batch_size, history_length, target_dim)
            past_is_pad (torch.Tensor): Indicator whether past target values have been padded. Shape: (batch_size, history_length)
            future_time_feat (torch.Tensor): Future time features. Shape: (batch_size, prediction_length, num_features)
            future_target_cdf (torch.Tensor): Future marginal CDF transformed target values. Shape: (batch_size, prediction_length, target_dim)
            future_observed_values (torch.Tensor): Indicator whether future values were observed. Shape: (batch_size, prediction_length, target_dim)

        Returns:
            Tuple containing loss, likelihoods, and distribution arguments.
        """
        seq_len = self.context_length + self.prediction_length

        rnn_outputs, _, scale, _, _ = self.unroll_encoder(
            past_time_feat=past_time_feat,
            past_target_cdf=past_target_cdf,
            past_observed_values=past_observed_values,
            past_is_pad=past_is_pad,
            future_time_feat=future_time_feat,
            future_target_cdf=future_target_cdf,
            target_dimension_indicator=target_dimension_indicator,
        )

        target = torch.cat(
            (past_target_cdf[:, -self.context_length :, ...], future_target_cdf),
            dim=1,
        )

        distr_args = self.distr_args(rnn_outputs=rnn_outputs)
        if self.scaling:
            self.diffusion.scale = scale

        likelihoods = self.diffusion.log_prob(target, distr_args).unsqueeze(-1)

        past_observed_values = torch.min(
            past_observed_values, 1 - past_is_pad.unsqueeze(-1)
        )

        observed_values = torch.cat(
            (
                past_observed_values[:, -self.context_length :, ...],
                future_observed_values,
            ),
            dim=1,
        )

        loss_weights, _ = observed_values.min(dim=-1, keepdim=True)
        loss = weighted_average(likelihoods, weights=loss_weights, dim=1)

        return (loss.mean(), likelihoods, distr_args)


class TimeGradPredictionNetwork(TimeGradTrainingNetwork):
    def __init__(self, num_parallel_samples: int, **kwargs) -> None:
        """
        Initializes the TimeGrad Prediction Network.

        Args:
            num_parallel_samples (int): Number of parallel samples to generate.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(**kwargs)
        self.num_parallel_samples = num_parallel_samples

        # For decoding, the lags are shifted by one.
        self.shifted_lags = [l - 1 for l in self.lags_seq]

    def sampling_decoder(
        self,
        past_target_cdf: torch.Tensor,
        target_dimension_indicator: torch.Tensor,
        time_feat: torch.Tensor,
        scale: torch.Tensor,
        begin_states: Union[List[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """
        Computes sample paths by unrolling the RNN starting with an initial input and state.

        Args:
            past_target_cdf (torch.Tensor): Past marginal CDF transformed target values. Shape: (batch_size, history_length, target_dim)
            target_dimension_indicator (torch.Tensor): Indices of the target dimension. Shape: (batch_size, target_dim)
            time_feat (torch.Tensor): Dynamic features of future time series. Shape: (batch_size, history_length, num_features)
            scale (torch.Tensor): Scaling factors. Shape: (batch_size, 1, target_dim)
            begin_states (Union[List[torch.Tensor], torch.Tensor]): Initial states for the RNN. Shape depends on RNN type.

        Returns:
            torch.Tensor: Sampled paths. Shape: (batch_size, num_parallel_samples, prediction_length, target_dim)
        """
        def repeat(tensor, dim=0):
            return tensor.repeat_interleave(repeats=self.num_parallel_samples, dim=dim)

        repeated_past_target_cdf = repeat(past_target_cdf)
        repeated_time_feat = repeat(time_feat)
        repeated_scale = repeat(scale)
        if self.scaling:
            self.diffusion.scale = repeated_scale
        repeated_target_dimension_indicator = repeat(target_dimension_indicator)

        if self.cell_type == "LSTM":
            repeated_states = [repeat(s, dim=1) for s in begin_states]
        else:
            repeated_states = repeat(begin_states, dim=1)

        future_samples = []

        for k in range(self.prediction_length):
            lags = self.get_lagged_subsequences(
                sequence=repeated_past_target_cdf,
                sequence_length=self.history_length + k,
                indices=self.shifted_lags,
                subsequences_length=1,
            )

            rnn_outputs, repeated_states, _, _ = self.unroll(
                begin_state=repeated_states,
                lags=lags,
                scale=repeated_scale,
                time_feat=repeated_time_feat[:, k : k + 1, ...],
                target_dimension_indicator=repeated_target_dimension_indicator,
                unroll_length=1,
            )

            distr_args = self.distr_args(rnn_outputs=rnn_outputs)
            new_samples = self.diffusion.sample(cond=distr_args)

            future_samples.append(new_samples)
            repeated_past_target_cdf = torch.cat(
                (repeated_past_target_cdf, new_samples), dim=1
            )

        samples = torch.cat(future_samples, dim=1)
        return samples.reshape(
            (
                -1,
                self.num_parallel_samples,
                self.prediction_length,
                self.target_dim,
            )
        )

    def forward(
        self,
        target_dimension_indicator: torch.Tensor,
        past_time_feat: torch.Tensor,
        past_target_cdf: torch.Tensor,
        past_observed_values: torch.Tensor,
        past_is_pad: torch.Tensor,
        future_time_feat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predicts samples given the trained TimeGrad model.

        Args:
            target_dimension_indicator (torch.Tensor): Indices of the target dimension. Shape: (batch_size, target_dim)
            past_time_feat (torch.Tensor): Dynamic features of past time series. Shape: (batch_size, history_length, num_features)
            past_target_cdf (torch.Tensor): Past marginal CDF transformed target values. Shape: (batch_size, history_length, target_dim)
            past_observed_values (torch.Tensor): Indicator whether values were observed. Shape: (batch_size, history_length, target_dim)
            past_is_pad (torch.Tensor): Indicator whether past target values have been padded. Shape: (batch_size, history_length)
            future_time_feat (torch.Tensor): Future time features. Shape: (batch_size, prediction_length, num_features)

        Returns:
            torch.Tensor: Sampled paths. Shape: (batch_size, num_parallel_samples, prediction_length, target_dim)
        """
        past_observed_values = torch.min(
            past_observed_values, 1 - past_is_pad.unsqueeze(-1)
        )

        _, begin_states, scale, _, _ = self.unroll_encoder(
            past_time_feat=past_time_feat,
            past_target_cdf=past_target_cdf,
            past_observed_values=past_observed_values,
            past_is_pad=past_is_pad,
            future_time_feat=None,
            future_target_cdf=None,
            target_dimension_indicator=target_dimension_indicator,
        )

        return self.sampling_decoder(
            past_target_cdf=past_target_cdf,
            target_dimension_indicator=target_dimension_indicator,
            time_feat=future_time_feat,
            scale=scale,
            begin_states=begin_states,
        )