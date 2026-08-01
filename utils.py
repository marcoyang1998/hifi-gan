import glob
import os
import re
import matplotlib
import torch
from torch.nn.utils import weight_norm
matplotlib.use("Agg")
import matplotlib.pylab as plt


def plot_spectrogram(spectrogram):
    fig, ax = plt.subplots(figsize=(10, 2))
    im = ax.imshow(spectrogram, aspect="auto", origin="lower",
                   interpolation='none')
    plt.colorbar(im, ax=ax)

    fig.canvas.draw()
    plt.close()

    return fig


def init_weights(m, mean=0.0, std=0.01):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        m.weight.data.normal_(mean, std)


def apply_weight_norm(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        weight_norm(m)


def get_padding(kernel_size, dilation=1):
    return int((kernel_size*dilation - dilation)/2)


def load_checkpoint(filepath, device):
    assert os.path.isfile(filepath)
    print("Loading '{}'".format(filepath))
    checkpoint_dict = torch.load(filepath, map_location=device)
    print("Complete.")
    return checkpoint_dict


def save_checkpoint(filepath, obj):
    print("Saving checkpoint to {}".format(filepath))
    temporary = "{}.tmp-{}".format(filepath, os.getpid())
    torch.save(obj, temporary)
    os.replace(temporary, filepath)
    print("Complete.")


def scan_checkpoint(cp_dir, prefix):
    pattern = os.path.join(cp_dir, prefix + '????????')
    cp_list = glob.glob(pattern)
    if len(cp_list) == 0:
        return None
    return sorted(cp_list)[-1]


def scan_paired_checkpoints(cp_dir):
    def steps(prefix):
        result = {}
        for path in glob.glob(os.path.join(cp_dir, prefix + '*')):
            match = re.fullmatch(r'{}(\d+)'.format(re.escape(prefix)), os.path.basename(path))
            if match:
                result[int(match.group(1))] = path
        return result

    generators = steps('g_')
    discriminators = steps('do_')
    common = sorted(set(generators).intersection(discriminators))
    if not common:
        return None, None
    latest = common[-1]
    return generators[latest], discriminators[latest]


def prune_checkpoints(cp_dir, keep_last, milestone_interval):
    if keep_last <= 0:
        return
    pairs = []
    for generator_path in glob.glob(os.path.join(cp_dir, 'g_*')):
        match = re.fullmatch(r'g_(\d+)', os.path.basename(generator_path))
        if not match:
            continue
        step = int(match.group(1))
        discriminator_path = os.path.join(cp_dir, 'do_{:08d}'.format(step))
        if os.path.isfile(discriminator_path):
            pairs.append((step, generator_path, discriminator_path))
    pairs.sort()
    retained_steps = {step for step, _, _ in pairs[-keep_last:]}
    if milestone_interval > 0:
        retained_steps.update(
            step for step, _, _ in pairs if step % milestone_interval == 0
        )
    for step, generator_path, discriminator_path in pairs:
        if step not in retained_steps:
            os.remove(generator_path)
            os.remove(discriminator_path)
