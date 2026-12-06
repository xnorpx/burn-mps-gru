//! Single-node `Autodiff` integration for [`GruBackend`].
//!
//! Instead of recording ~30 autodiff nodes per timestep across the entire
//! sequence length, this records one `GruBackward` node per GRU layer and
//! delegates the entire backward pass to [`GruBackend::gru_backward`].

use burn::backend::autodiff::{
    Autodiff, NodeId,
    checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn::backend::tensor::FloatTensor;

use crate::extension::{GruBackend, GruBackwardOutput};

impl<B: GruBackend, C: CheckpointStrategy> GruBackend for Autodiff<B, C> {
    fn gru_forward(
        x: FloatTensor<Self>,
        w_ih: FloatTensor<Self>,
        w_hh: FloatTensor<Self>,
        b_ih: FloatTensor<Self>,
        b_hh: FloatTensor<Self>,
        h0: FloatTensor<Self>,
        batch_first: bool,
        reset_after: bool,
        bidirectional: bool,
        has_bias: bool,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct GruBackwardOp;

        impl<B: GruBackend> Backward<B, 6> for GruBackwardOp {
            type State = (
                NodeId,
                NodeId,
                NodeId,
                NodeId,
                NodeId,
                NodeId,
                FloatTensor<B>,
                FloatTensor<B>,
                bool,
                bool,
                bool,
                bool,
            );

            fn backward(
                self,
                ops: Ops<Self::State, 6>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [node_x, node_w_ih, node_w_hh, node_b_ih, node_b_hh, node_h0] = ops.parents;
                let grad_output = grads.consume::<B>(&ops.node);
                let (
                    x_id,
                    w_ih_id,
                    w_hh_id,
                    b_ih_id,
                    b_hh_id,
                    h0_id,
                    output,
                    z_state,
                    batch_first,
                    reset_after,
                    bidirectional,
                    has_bias,
                ) = ops.state;

                let x = checkpointer.retrieve_node_output::<FloatTensor<B>>(x_id);
                let w_ih = checkpointer.retrieve_node_output::<FloatTensor<B>>(w_ih_id);
                let w_hh = checkpointer.retrieve_node_output::<FloatTensor<B>>(w_hh_id);
                let b_ih = checkpointer.retrieve_node_output::<FloatTensor<B>>(b_ih_id);
                let b_hh = checkpointer.retrieve_node_output::<FloatTensor<B>>(b_hh_id);
                let h0 = checkpointer.retrieve_node_output::<FloatTensor<B>>(h0_id);

                let bwd = B::gru_backward(
                    x,
                    w_ih,
                    w_hh,
                    b_ih,
                    b_hh,
                    h0,
                    output,
                    z_state,
                    grad_output,
                    batch_first,
                    reset_after,
                    bidirectional,
                    has_bias,
                );

                if let Some(node) = node_x {
                    grads.register::<B>(node.id, bwd.grad_x);
                }
                if let Some(node) = node_w_ih {
                    grads.register::<B>(node.id, bwd.grad_w_ih);
                }
                if let Some(node) = node_w_hh {
                    grads.register::<B>(node.id, bwd.grad_w_hh);
                }
                if let Some(node) = node_b_ih {
                    grads.register::<B>(node.id, bwd.grad_b_ih);
                }
                if let Some(node) = node_b_hh {
                    grads.register::<B>(node.id, bwd.grad_b_hh);
                }
                if let Some(node) = node_h0 {
                    grads.register::<B>(node.id, bwd.grad_h0);
                }
            }
        }

        match GruBackwardOp
            .prepare::<C>([
                x.node(),
                w_ih.node(),
                w_hh.node(),
                b_ih.node(),
                b_hh.node(),
                h0.node(),
            ])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let x_id = prep.checkpoint(&x);
                let w_ih_id = prep.checkpoint(&w_ih);
                let w_hh_id = prep.checkpoint(&w_hh);
                let b_ih_id = prep.checkpoint(&b_ih);
                let b_hh_id = prep.checkpoint(&b_hh);
                let h0_id = prep.checkpoint(&h0);

                let (output, z_state) = B::gru_forward_train(
                    x.into_primitive(),
                    w_ih.into_primitive(),
                    w_hh.into_primitive(),
                    b_ih.into_primitive(),
                    b_hh.into_primitive(),
                    h0.into_primitive(),
                    batch_first,
                    reset_after,
                    bidirectional,
                    has_bias,
                );

                prep.finish(
                    (
                        x_id,
                        w_ih_id,
                        w_hh_id,
                        b_ih_id,
                        b_hh_id,
                        h0_id,
                        output.clone(),
                        z_state,
                        batch_first,
                        reset_after,
                        bidirectional,
                        has_bias,
                    ),
                    output,
                )
            }
            OpsKind::UnTracked(prep) => {
                let output = B::gru_forward(
                    x.into_primitive(),
                    w_ih.into_primitive(),
                    w_hh.into_primitive(),
                    b_ih.into_primitive(),
                    b_hh.into_primitive(),
                    h0.into_primitive(),
                    batch_first,
                    reset_after,
                    bidirectional,
                    has_bias,
                );
                prep.finish(output)
            }
        }
    }

    fn gru_forward_train(
        _x: FloatTensor<Self>,
        _w_ih: FloatTensor<Self>,
        _w_hh: FloatTensor<Self>,
        _b_ih: FloatTensor<Self>,
        _b_hh: FloatTensor<Self>,
        _h0: FloatTensor<Self>,
        _batch_first: bool,
        _reset_after: bool,
        _bidirectional: bool,
        _has_bias: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        panic!("gru_forward_train is an internal primitive; call gru_forward instead")
    }

    fn gru_backward(
        _x: FloatTensor<Self>,
        _w_ih: FloatTensor<Self>,
        _w_hh: FloatTensor<Self>,
        _b_ih: FloatTensor<Self>,
        _b_hh: FloatTensor<Self>,
        _h0: FloatTensor<Self>,
        _output: FloatTensor<Self>,
        _z_state: FloatTensor<Self>,
        _grad_output: FloatTensor<Self>,
        _batch_first: bool,
        _reset_after: bool,
        _bidirectional: bool,
        _has_bias: bool,
    ) -> GruBackwardOutput<Self> {
        panic!("second-order differentiation through fused GRU backward is not supported")
    }
}
