"""Paired offline follow-up timing check on a cached Qwen 3.5 snapshot."""
import statistics
from larpy.runtime import Runtime, PROFILES

engine = Runtime()
model = "mlx-community/Qwen3.5-4B-MLX-4bit"
try:
    caps = engine.verify(model)
    assert "mlx_path" in caps
    def reply(history, reuse):
        parts=[]
        stats=engine.mlx.generate(caps["mlx_path"],history,PROFILES["Balanced"],40,
                                lambda ev:parts.append(ev["text"]),engine.cancelled,reuse)
        print(stats,flush=True)
        return "".join(parts),stats

    reply([{"role":"user","content":"Say hi."}],False)
    cold, warm = [], []
    for i in range(3):
        text = " ".join(f"Batch {j} contained {j*3+i} red marbles and {j+2} blue marbles." for j in range(1,36))
        history=[{"role":"user","content":text+" Which batch had the most red marbles? Answer with the batch number only."}]
        def prepare():
            answer,_ = reply(history,True)
            return history + [{"role":"assistant","content":answer},{"role":"user","content":"How many blue marbles were in that batch? Reply only with the number."}]
        follow=prepare()
        if i==1:
            a,x=reply(follow,False)
            assert follow==prepare()
            b,y=reply(follow,True)
        else:
            b,y=reply(follow,True)
            a,x=reply(follow,False)
        print("text match",a==b,repr(b),flush=True)
        assert a==b and y["cached"] and not x["cached"]
        cold.append(x["first"])
        warm.append(y["first"])
    print('Uncached and cached medians',statistics.median(cold),statistics.median(warm))
finally:
    engine.close()
