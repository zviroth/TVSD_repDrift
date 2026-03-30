import numpy as np
import time




def run_validation_step(
    epoch,
    cfg,
    net,
    val_img_data,
    val_neural_data,
    criterion,
    cum_time,
    cum_loss,
    plt_line,
    axis,
    fig,
    loss_plot_path
):
    """
    Runs validation evaluation, printing, plotting, and returns val_corr.
    Resets cum_time and cum_loss so caller can reassign them.
    """

    # Forward pass
    print("net device:", next(net.parameters()).device)
    print("val_img_data:", val_img_data.dtype, val_img_data.device, val_neural_data.dtype, val_neural_data.device) #val_img_data: torch.float32 mps:0 torch.float32 mps:0

    val_outputs = net(val_img_data).squeeze()
    print("val_outputs and val_neural_data: ", val_outputs.shape, val_neural_data.shape)
    val_loss = criterion(val_outputs, val_neural_data) 
    #task: maybe one is wrong data type
    # if not (target.size() == input.size())

    print("val_outputs: ", val_outputs[:,0].shape, val_neural_data[:,0].shape) #val_outputs:  torch.Size([40]) torch.Size([40])

    # Correlation metric
    corrs = []
    for n in range(val_outputs.shape[1]):
        corrs.append(np.corrcoef(
            val_outputs[:, n].cpu().detach().numpy(),
            val_neural_data[:, n].cpu().detach().numpy())[1, 0]
        )

    val_corr = np.median(corrs)

    # Logging & plotting
    tic_test = time.time()

    print('======================')
    print(time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))

    no_epoch = epoch / (cfg["save_epochs"] - 1)
    mean_time = cum_time / float(cfg["save_epochs"])
    mean_loss = cum_loss / float(cfg["save_epochs"])

    if hasattr(mean_loss, "is_cuda") and mean_loss.is_cuda:
        mean_loss = mean_loss.data.cpu()

    print(f'epoch {int(epoch)}/{cfg["nb_epochs"]} mean time: {mean_time:.3f}s')
    print(f'epoch {int(epoch)}/{cfg["nb_epochs"]} mean loss: {mean_loss:.3f}')
    print(f'epoch {int(no_epoch)} validation loss: {val_loss:.3f}')
    print(f'epoch {int(no_epoch)} validation corr: {val_corr:.3f}')

    # Update plot
    plt_line.set_xdata(np.append(plt_line.get_xdata(), no_epoch))
    plt_line.set_ydata(np.append(plt_line.get_ydata(), mean_loss))
    axis.relim()
    axis.autoscale_view()
    fig.savefig(loss_plot_path)

    print('======================')
    print('Test time: ', time.time() - tic_test)

    # Reset counters for next cycle
    return corrs, 0.0, 0.0
