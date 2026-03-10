import torch
import torch.nn as nn
import argparse
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from torch.autograd import Variable
import os
import time
import random
from dataset2 import HyperDatasetValid, HyperDatasetTrain1 # Clean Data set
from architecture.GMSR import GMSR
from utils import AverageMeter, initialize_logger, save_checkpoint, record_loss2, Loss_RMSE, Loss_PSNR, Loss_train3, LossTrainCSS2, Loss_valid,Loss_ssim_hyper, Loss_MRAE
import cv2
import math
# utilsX

os.environ["CUDA_DEVICE_ORDER"] = 'PCI_BUS_ID'
# Allow user to control GPU via environment variable (default to "1" for backward compatibility)
gpu_env = os.environ.get("CUDA_VISIBLE_DEVICES", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = gpu_env

# 19 1e-4 pretrain 1e-5
parser = argparse.ArgumentParser(description="SSR")
parser.add_argument("--batchSize", type=int, default=20, help="batch size")
parser.add_argument("--end_epoch", type=int, default=100+1, help="number of epochs")
parser.add_argument("--init_lr", type=float, default=1e-4, help="initial learning rate")
parser.add_argument("--decay_power", type=float, default=1.5, help="decay power")
parser.add_argument("--trade_off", type=float, default=0, help="trade_off")
parser.add_argument("--max_iter", type=float, default=1000000, help="max_iter")
parser.add_argument("--outf", type=str, default="results/GMSR", help='path log files')
parser.add_argument("--finetune_mode", type=str, default='none', choices=['none','scale_only','scale_plus_lastblock'], help='finetune mode to control which params are trainable')
parser.add_argument("--data_root", type=str, default=None, help='Optional dataset root to override HYPER_DATA_ROOT')
opt = parser.parse_args()


def main():
    if torch.cuda.is_available():
        print("可用的GPU数量：", torch.cuda.device_count())
    else:
        print("GPU，PyTorch")
    cudnn.benchmark = True
    # Auto-resume: if a checkpoint exists in output folder, pick the latest net_*epoch.pth
    try:
        import glob
        ckpts = glob.glob(os.path.join(opt.outf, 'net_*epoch.pth'))
        if len(ckpts) > 0:
            # pick highest epoch number
            def epoch_from_name(p):
                base = os.path.basename(p)
                try:
                    return int(base.split('_')[1].replace('epoch.pth', '').replace('epoch.pth', '').replace('epoch.pth', ''))
                except Exception:
                    # fallback to parse digits
                    import re
                    m = re.search(r'net_(\d+)epoch', base)
                    return int(m.group(1)) if m else 0
            ckpts.sort(key=epoch_from_name)
            resume_file = ckpts[-1]
        else:
            resume_file = ''
    except Exception:
        resume_file = ''
    # load dataset
    print("\nloading dataset ...")
    train_data1 = HyperDatasetTrain1(mode='train')
    print("Train set samples: ", len(train_data1))
    val_data = HyperDatasetValid(mode='valid')
    print("Validation set samples: ", len(val_data))
    # Data Loader (Input Pipeline)
    # Allow tuning number of workers via environment variables for quick dry-runs
    try:
        num_workers_train = int(os.environ.get('NUM_WORKERS_TRAIN', '4'))
    except Exception:
        num_workers_train = 4
    try:
        num_workers_val = int(os.environ.get('NUM_WORKERS_VAL', '2'))
    except Exception:
        num_workers_val = 2

    train_loader1 = DataLoader(dataset=train_data1, batch_size=opt.batchSize, shuffle=True, num_workers=num_workers_train, pin_memory=True, drop_last=True)
    train_loader = [train_loader1]
    val_loader = DataLoader(dataset=val_data, batch_size=1,  shuffle=False, num_workers=num_workers_val, pin_memory=True)

    # model
    print("\nbuilding models_baseline ...")

    model = GMSR(decoder=True)
    print('Parameters number is ', sum(param.numel() for param in model.parameters()))
    criterion = torch.nn.L1Loss().cuda()
    #criterion = nn.MSELoss()
    # criterion = Loss_MRAE()
    # criterion_train = LossTrainCSS2()
    # criterion_train_2 = Loss_ssim_hyper()
    # criterion_train_3 = Loss_train3()
    criterion_valid_mrae = Loss_valid() #mrae
    criterion_valid_psnr = Loss_PSNR()
    criterion_valid_rmse = Loss_RMSE()
    print(torch.cuda.device_count())
    if opt.data_root is not None:
        os.environ['HYPER_DATA_ROOT'] = opt.data_root

    if torch.cuda.is_available():
        model.cuda()

        # Configure finetune training policy: freeze/unfreeze parameters depending on mode
        if opt.finetune_mode == 'scale_only':
            print('Finetune mode: scale_only -> FREEZE ALL then unfreeze ONLY model.scale & model.bias')
            # Authoritative freeze: no name matching, zero ambiguity
            for p in model.parameters():
                p.requires_grad = False
            # Unfreeze DASC params explicitly by attribute
            try:
                model.scale.requires_grad = True
                model.bias.requires_grad = True
            except Exception:
                # If attributes not found, fall back to name-based conservative unfreeze
                print('Warning: model.scale/model.bias not found, falling back to name-match unfreeze')
                for name, p in model.named_parameters():
                    if name.endswith('.scale') or name.endswith('.bias') or name == 'scale' or name == 'bias':
                        p.requires_grad = True
        elif opt.finetune_mode == 'scale_plus_lastblock':
            print('Finetune mode: scale_plus_lastblock -> train scale/bias and last block (VSS3/conv3/output3)')
            for name, p in model.named_parameters():
                if ('scale' in name) or ('bias' in name) or ('VSS3' in name) or ('conv3' in name) or ('output3' in name) or ('spectral_attention3' in name):
                    p.requires_grad = True
                else:
                    p.requires_grad = False

        # Wrap model for multi-GPU after requires_grad configured
        model = nn.DataParallel(model)
        criterion.cuda()
        criterion_valid_mrae.cuda()
        criterion_valid_psnr.cuda()
        criterion_valid_rmse.cuda()

    # Parameters, Loss and Optimizer
    # Create optimizer only over parameters that require gradients (useful for finetune modes)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print('Trainable parameters:', sum(p.numel() for p in trainable_params))
    if len(trainable_params) == 0:
        print('Warning: no trainable parameters found. Check --finetune_mode setting.')
    optimizer = optim.Adam(trainable_params, lr=opt.init_lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=0)
    start_epoch = 0
    iteration = 0
    record_val_loss = 1000
    record_psnr_loss = 0
    # 原来是1e-8
    # optimizer was created above over trainable_params


    # visualzation
    if not os.path.exists(opt.outf):
        os.makedirs(opt.outf)
    loss_csv = open(os.path.join(opt.outf, 'loss.csv'), 'a+')
    log_dir = os.path.join(opt.outf, 'train.log')
    logger = initialize_logger(log_dir)

    # Resume (if resume_file set above)
    if resume_file:
        if os.path.isfile(resume_file):
            print("=> loading checkpoint '{}'".format(resume_file))
            checkpoint = torch.load(resume_file)
            start_epoch = checkpoint['epoch']
            iteration = checkpoint['iter']
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])

    pretrain_file = ''
    if pretrain_file:
        if os.path.isfile(pretrain_file):
            print("=> loading checkpoint '{}'".format(pretrain_file))
            checkpoint = torch.load(pretrain_file)
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])

    for epoch in range(start_epoch+1, opt.end_epoch):
        start_time = time.time()
        train_loss,iteration, lr = train(train_loader, model,criterion, optimizer, epoch, iteration, opt.init_lr, opt.decay_power, opt.trade_off)
        val_loss, val_rmse, val_psnr = validate(val_loader, model,criterion_valid_mrae, criterion_valid_rmse, criterion_valid_psnr)
        # Save model
        if val_psnr > record_psnr_loss or epoch == (opt.end_epoch - 1):
            save_checkpoint(opt.outf, epoch, iteration, model, optimizer)
            # Also export dataset-adaptive calibration (if model exposes it). Save next to checkpoints.
            try:
                cal_path = os.path.join(opt.outf, 'calibration.npz')
                # handle DataParallel wrapper
                if hasattr(model, 'module') and hasattr(model.module, 'save_calibration'):
                    model.module.save_calibration(cal_path)
                    print('Saved calibration to', cal_path)
                elif hasattr(model, 'save_calibration'):
                    model.save_calibration(cal_path)
                    print('Saved calibration to', cal_path)
            except Exception as e:
                print('Warning: failed to save calibration:', e)
            if val_psnr > record_psnr_loss:
                record_psnr_loss = val_psnr
        # print loss
        end_time = time.time()
        epoch_time = end_time - start_time
        print("Epoch [%02d], Iter[%06d], Time:%.9f, learning rate : %.9f, Train Loss: %.9f ,Test MRAE: %.9f Test RMSE: %.9f Test PSNR: %.9f"
              % (epoch, iteration, epoch_time, lr, train_loss, val_loss, val_rmse, val_psnr))
        # save loss
        record_loss2(loss_csv,epoch, iteration, epoch_time, lr, train_loss, val_loss, val_rmse, val_psnr)
        logger.info("Epoch [%02d], Iter[%06d], Time:%.9f, learning rate : %.9f, Train Loss: %.9f , Test MRAE: %.9f Test RMSE: %.9f Test PSNR: %.9f "
              % (epoch, iteration, epoch_time, lr, train_loss, val_loss, val_rmse, val_psnr))
        # 将每一个epoch的数据保存到train.log文件中

# Training
def train(train_loader, model, criterion, optimizer, epoch, iteration, init_lr, decay_power, trade_off):
    model.train()
    random.shuffle(train_loader)
    losses = AverageMeter()
    lr = init_lr
    for k, train_data_loader in enumerate(train_loader):
        for i, (images, labels) in enumerate(train_data_loader):
            labels = labels.cuda()
            images = images.cuda()

            images = Variable(images)
            labels = Variable(labels)
            lr = poly_lr_scheduler(optimizer, init_lr, iteration, max_iter=opt.max_iter, power=decay_power)
            iteration = iteration + 1
            output = model(images)
            loss = criterion(output, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.update(loss.data)
            # Intentionally no per-iteration prints to keep terminal clean. Per-epoch stats only.

    return losses.avg,iteration, lr


def validate(val_loader, model, criterion_mrae,criterion_rmse,criterion_psnr):
    model.eval()
    losses_mrae = AverageMeter()
    losses_rmse = AverageMeter()
    losses_psnr = AverageMeter()

    for i, (input, target) in enumerate(val_loader):
        input = input.cuda()
        target = target.cuda()
        with torch.no_grad():
            # compute output
            output= model(input)
            # Per-sample NaN/Inf check to catch bad predictions early and save debug data
            try:
                has_nan = torch.isnan(output).any() or torch.isinf(output).any()
            except Exception:
                has_nan = False
            try:
                target_bad = torch.isnan(target).any() or torch.isinf(target).any()
            except Exception:
                target_bad = False
            if has_nan or target_bad:
                # Save a small debug NPZ containing the offending output and target for inspection
                try:
                    import numpy as _np
                    debug_dir = os.path.join(opt.outf, 'debug_bad_samples')
                    os.makedirs(debug_dir, exist_ok=True)
                    dump_path = os.path.join(debug_dir, f'bad_val_sample_{i}.npz')
                    _np.savez(dump_path, output=output.cpu().numpy(), target=target.cpu().numpy())
                    print(f"Warning: NaN/Inf detected in validation sample {i}. Saved debug to {dump_path}")
                except Exception as e:
                    print('Warning: failed to save debug bad sample:', e)
                # skip this sample to avoid contaminating aggregated metrics
                continue
            loss_mrae = criterion_mrae(output, target)
            loss_rmse = criterion_rmse(output, target)
            loss_psnr = criterion_psnr(output, target)
        # record loss
        losses_mrae.update(loss_mrae.data)
        losses_rmse.update(loss_rmse.data)
        losses_psnr.update(loss_psnr.data)


    return losses_mrae.avg, losses_rmse.avg, losses_psnr.avg


# Learning rate
def poly_lr_scheduler(optimizer, init_lr, iteraion, lr_decay_iter=1, max_iter=100, power=0.9):
    """Polynomial decay of learning rate
        :param init_lr is base learning rate
        :param iter is a current iteration
        :param lr_decay_iter how frequently decay occurs, default is 1
        :param max_iter is number of maximum iterations
        :param power is a polymomial power

    """
    if iteraion % lr_decay_iter or iteraion > max_iter:
        return optimizer

    lr = init_lr*(1 - iteraion/max_iter)**power
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    return lr


if __name__ == '__main__':
    main()
    print(torch.__version__)
