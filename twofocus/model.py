"""Equal-loss and stationary endpoints for two-focus transfers."""
import torch


def endpoint(x, y, a, b, path):
    if path:
        return (b*x-a*y)/(a+b)
    r, s = torch.hypot(x, a), torch.hypot(y, b)
    c = r+s
    return 2*c*(x*s-y*r)/((c-x-y)*(c+x+y))


def segment(arm, x, y, a, b):
    """Intersect the signed feasible intervals for both bias extremes."""
    if arm not in ("ellipse", "path"):
        raise ValueError(arm)
    path = arm == "path"
    left = endpoint(x-.5, y-.5, a, b, path)
    right = endpoint(x+.5, y+.5, a, b, path)
    return torch.minimum(left, right).relu()-torch.minimum(-left, -right).relu()


def check():
    gen = torch.Generator().manual_seed(8000)
    def rand(*shape):
        return torch.rand(*shape, generator=gen, dtype=torch.double)
    x, y = (4*rand(2, 4096)-2).unbind(0)
    a, b = (.05+4*rand(2, 4096)).unbind(0)
    b[:32] = a[:32]
    t = segment("ellipse", x, y, a, b)
    path = segment("path", x, y, a, b)
    def change(step, bias):
        return (torch.hypot(x+bias-step, a)+torch.hypot(y+bias+step, b)
                -torch.hypot(x+bias, a)-torch.hypot(y+bias, b))
    err = dict(reversal=float((t+segment("ellipse", y, x, b, a)).abs().max()),
               root=float(change(endpoint(x, y, a, b, False), 0).abs().max()),
               containment=float((path.abs()-t.abs()).relu().max()), ideal=0.)
    for bias in torch.linspace(-.5, .5, 41):
        err["ideal"] = max(err["ideal"], float(change(t, bias).max()))
    above = torch.where(t >= 0, t+1e-4, t-1e-4)
    assert (torch.maximum(change(above, -.5), change(above, .5)) > 0).all()
    assert max(err.values()) < 1e-9
    args = tuple(v[64:74].clone().requires_grad_() for v in (x, y, a, b))
    assert torch.autograd.gradcheck(lambda *v: segment("ellipse", *v), args)
    return err
