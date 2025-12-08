######
# Grid search:
######

import pickle
import numpy as np
import torch
from lucent.util import set_seed

def obtain_parameters(
        layers,
        learning_rates,
        smooth_weights,
        sparse_weights,
        weight_decays,
        seed,
        inceptionv1,
        Model,
        n_neurons,
        GPU,
        lr_decay_step,
        lr_decay_gamma,
        batch_size,
        train_data,
        img_data,
        grid_epochs,
        grid_save_epochs,
        smoothing_laplacian_loss,
        time,
        layer, # (only used when grid_search=False)
        grid_filename, #if load pre-trained parameters
        grid_search=False,
        debug=False,
    ):
    iter1_done = False
    if grid_search:
        params = []
        val_corrs = []
        for layer in layers:
            print('======================')
            print('Backbone: ' + layer)
            for learning_rate in learning_rates:
                for smooth_weight in smooth_weights:
                    for sparse_weight in sparse_weights:
                        for weight_decay in weight_decays:
                            
                            set_seed(seed)
                            if iter1_done:
                                del pretrained_model
                                del net
                                del criterion
                                del optimizer
                                del scheduler
                                
                            iter1_done = True

                            # model, wrapped in DataParallel and moved to GPU
                            pretrained_model = inceptionv1(pretrained=True)
                            if GPU:
                                net = Model(pretrained_model,layer,n_neurons,torch.device("cuda:0" if GPU else "cpu"))
                                net.initialize()
                                net = torch.nn.DataParallel(net)
                                net = net.cuda()
                            else:
                                net = Model(pretrained_model,layer,n_neurons,torch.device("cuda:0" if GPU else "cpu"))
                                net.initialize()
                                print('Initialized using Xavier')
                                net = torch.nn.DataParallel(net)
                                print("Training on CPU")

                            # loss function
                            criterion = torch.nn.MSELoss()

                            # optimizer and lr scheduler
                            optimizer = torch.optim.Adam(
                                [net.module.w_s,net.module.w_f],
                                lr=learning_rate,
                                weight_decay=weight_decay)
                            scheduler = torch.optim.lr_scheduler.StepLR(
                                optimizer,
                                step_size=lr_decay_step,
                                gamma=lr_decay_gamma)

                            cum_time = 0.0
                            cum_time_data = 0.0
                            cum_loss = 0.0
                            optimizer.step()
                            for epoch in range(grid_epochs):
                                # adjust learning rate
                                scheduler.step()
                                torch.cuda.empty_cache()
                                # get the inputs & wrap them in tensor
                                batch_idx = np.random.choice(np.linspace(0,train_data.shape[0]-1,train_data.shape[0]), 
                                                            size=batch_size,replace=False).astype('int')

                                if GPU:
                                    neural_batch = torch.tensor(train_data[batch_idx,:]).cuda()
                                    img_batch = img_data[batch_idx,:].cuda()
                                else:
                                    neural_batch = torch.tensor(train_data[batch_idx,:])
                                    img_batch = img_data[batch_idx,:]

                                # forward + backward + optimize
                                tic = time.time()
                                optimizer.zero_grad()
                                outputs = net(img_batch).squeeze()

                                loss = criterion(outputs, neural_batch.float()) + smoothing_laplacian_loss(net.module.w_s, 
                                                                                        torch.device("cuda:0" if GPU else "cpu"), 
                                                                                        weight=smooth_weight) \
                                                                                + sparse_weight * torch.norm(net.module.w_f,1)
                                #Loss calculation: MSE + Laplacian + L1 (+ L2)

                                loss.backward()
                                optimizer.step()
                                toc = time.time()

                                cum_time += toc - tic
                                cum_loss += loss.data.cpu()

                                # output & test
                                if epoch % grid_save_epochs == grid_save_epochs - 1:
                                    torch.cuda.empty_cache()
                                    neural_batch = torch.tensor(train_data[batch_idx,:]).cuda()
                                    img_batch = img_data[batch_idx,:].cuda()
                                    
                                    val_outputs = net(img_batch).squeeze()
                                    corrs = []
                                    for n in range(val_outputs.shape[1]):
                                        corrs.append(np.corrcoef(val_outputs[:,n].cpu().detach().numpy(),neural_batch[:,n].squeeze().cpu().detach().numpy())[1,0])
                                    val_corr = np.median(corrs)

                                    # print and plot time / loss
                                    print('======')
                                    print(time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
                                    no_epoch = epoch / (grid_save_epochs - 1)
                                    mean_loss = cum_loss / float(grid_save_epochs)
                                    if mean_loss.is_cuda:
                                        mean_loss = mean_loss.data.cpu()
                                    cum_time = 0.0
                                    cum_loss = 0.0


                            params.append([layer,learning_rate,smooth_weight,sparse_weight,weight_decay])
                            val_corrs.append(val_corr)
                            #print('======================')
                            print(f'learning rate: {learning_rate}')
                            print(f'smooth weight: {smooth_weight}')
                            print(f'sparse weight: {sparse_weight}')
                            print(f'weight decay: {weight_decay}')
                            print(f'Validation corr: {val_corr:.3f}')
                            #print('======')
            
            if debug: #debug mode to run only one iteration
                print("debug mode: break after one backbone")
                break

        # extract winning params
        val_corrs = np.array(val_corrs)
        layer = params[np.where(val_corrs==val_corrs.max())[0][0].astype('int')][0]
        learning_rate = params[np.where(val_corrs==val_corrs.max())[0][0].astype('int')][1]
        smooth_weight = params[np.where(val_corrs==val_corrs.max())[0][0].astype('int')][2]
        sparse_weight = params[np.where(val_corrs==val_corrs.max())[0][0].astype('int')][3]
        weight_decay = params[np.where(val_corrs==val_corrs.max())[0][0].astype('int')][4]

        # print winning params
        print('======================')
        print('Best backbone is: ' + layer)
        print('Best learning rate is: ' + str(learning_rate))
        print('Best smooth weight is: ' + str(smooth_weight))
        print('Best sparse weight is: ' + str(sparse_weight))
        print('Best weight decay is: ' + str(weight_decay))
        
        # save params
        output = {'val_corrs':val_corrs, 'params':params}
        f = open(grid_filename,"wb")
        pickle.dump(output,f) #save best hyperparameters as pkl files
        f.close()
    else:   
        print('======================')
        print('Backbone: ' + layer)
        f = open(grid_filename,"rb") #load pre-found grid
        cc = pickle.load(f)
        val_corrs = cc['val_corrs']
        params = cc['params']
        all_layers =  np.asarray(params)[:,0]
        val_corrs = np.array(val_corrs)
        max_layer = (np.max(val_corrs[all_layers == layer]))
        good_params = params[np.where(val_corrs==max_layer)[0][0].astype('int')]
        learning_rate = good_params[1]
        smooth_weight = good_params[2]
        sparse_weight = good_params[3]
        weight_decay = good_params[4]
        train_single_layer = True

    return {
        "learning_rate": learning_rate,
        "smooth_weight": smooth_weight,
        "sparse_weight": sparse_weight,
        "weight_decay": weight_decay,
        "layer": layer,
        "train_single_layer": True,
        "val_corrs": val_corrs,
        "params": params
    }