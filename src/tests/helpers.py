from typing import Any, Iterable, List, Optional, Sequence, Tuple
import torch


def get_test_devices() -> List[torch.device]:
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    return devices


def make_parity_inputs(
    shape: Tuple[int, ...],
    device: torch.device,
    requires_grad: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create identical random input tensors for reference and router runs."""
    ref_x = torch.randn(shape, device=device, requires_grad=requires_grad)
    router_x = ref_x.detach().clone().requires_grad_(requires_grad)
    return ref_x, router_x


def clone_parity_input(
    ref_x: torch.Tensor,
    requires_grad: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Prepare a pre-built tensor and an identical clone for parity testing."""
    ref_x.requires_grad_(requires_grad)
    router_x = ref_x.detach().clone().requires_grad_(requires_grad)
    return ref_x, router_x


def assert_tensor_lists_close(
    actual: Sequence[torch.Tensor],
    expected: Sequence[torch.Tensor],
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> None:
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        assert got.shape == want.shape
        assert torch.allclose(got, want, atol=atol, rtol=rtol)


def assert_parity_outputs(
    router_outputs: Tuple[Any, ...],
    ref_outputs: Tuple[Any, ...],
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> None:
    """Compare sequence output, final laterals, final backwards, and any custom vars."""
    assert len(router_outputs) == len(ref_outputs)
    assert router_outputs[0].shape == ref_outputs[0].shape
    assert torch.allclose(router_outputs[0], ref_outputs[0], atol=atol, rtol=rtol)

    for router_list, ref_list in zip(router_outputs[1:], ref_outputs[1:]):
        assert_tensor_lists_close(router_list, ref_list, atol=atol, rtol=rtol)


def state_loss(outputs: Tuple[Any, ...]) -> torch.Tensor:
    """Squared mean loss across sequence output, final laterals, and final backwards."""
    seq_out, laterals, backwards = outputs[0], outputs[1], outputs[2]
    return (
        seq_out.pow(2).mean()
        + sum(tensor.pow(2).mean() for tensor in laterals)
        + sum(tensor.pow(2).mean() for tensor in backwards)
    )


def assert_backward_parity(
    ref_loss: torch.Tensor,
    router_loss: torch.Tensor,
    ref_x: torch.Tensor,
    router_x: torch.Tensor,
    ref_params: Optional[Iterable[torch.nn.Parameter]] = None,
    router_params: Optional[Iterable[torch.nn.Parameter]] = None,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> None:
    """Run backward on both losses and verify matching input and parameter gradients."""
    ref_loss.backward()
    router_loss.backward()

    assert router_x.grad is not None and ref_x.grad is not None
    assert torch.allclose(router_x.grad, ref_x.grad, atol=atol, rtol=rtol)

    if ref_params is not None and router_params is not None:
        ref_list = list(ref_params)
        router_list = list(router_params)
        assert len(router_list) == len(ref_list)
        checked_any_grad = False
        for router_param, ref_param in zip(router_list, ref_list):
            # TorchScript fused backward graphs can emit all-zero gradients for
            # unused outputs where eager PyTorch leaves .grad as None.
            if ref_param.grad is None:
                if router_param.grad is not None:
                    assert torch.allclose(
                        router_param.grad,
                        torch.zeros_like(router_param.grad),
                        atol=atol,
                        rtol=rtol,
                    )
            elif router_param.grad is None:
                assert torch.allclose(
                    ref_param.grad,
                    torch.zeros_like(ref_param.grad),
                    atol=atol,
                    rtol=rtol,
                )
            else:
                assert torch.allclose(router_param.grad, ref_param.grad, atol=atol, rtol=rtol)
                checked_any_grad = True
        assert checked_any_grad