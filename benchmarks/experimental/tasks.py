import re,shutil,subprocess
from pathlib import Path
PROMPTS = ["Explain how a CPU cache works in detail with examples.",
           "Write a detailed Python tutorial on sorting a list.",
           "Summarize the trend in this workload log in detail.\n" + "\n".join(
               f"Batch {i}: {1024+i*4} tokens in {10+i} seconds." for i in range(16))]
PROBES = [
    ("Return only the integer printed by this Python snippet.\n"
     "xs = [2, 5, 4, 7, 3]\n"
     "print(sum(i * x for i, x in enumerate(xs) if x % 2))", "38"),
    ("A request starts at 10:12:45 and finishes at 10:14:15. It generated 1080 tokens. "
     "Return only its average tokens per second as an integer.", "12"),
    ("Give only Python code for an iterative function reverse(head) that reverses "
     "a singly linked list in place. Each node has a .next field. Handle an empty "
     "list and return the new head. Use O(1) extra space.", None),
]
def snapshot():
    s = subprocess.check_output(['/usr/sbin/sysctl','vm.swapusage','kern.memorystatus_vm_pressure_level'],text=True,timeout=4)
    value,unit = re.search(r'used\s*=\s*([0-9.]+)([KMGT])',s).groups()
    return dict(pressure=int(s.split()[-1]), swap_MiB=round(float(value)*1024**('KMGT'.index(unit)-1),2),
                free_disk_GiB=round(shutil.disk_usage(Path.home()).free/2**30,2))

