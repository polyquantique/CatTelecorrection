import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.colors import ListedColormap

from utils import Fock_cutoff_calc
from states import normalisation_constants, cat_lossy_discrete, Rx_norm, Rx_codeword_overlap
from performance import composite_Pauli_maps
from channel import channel_tensor_f1, channel_tensor_f1f2, apply_channel


plt.rcParams.update({
    "text.usetex": True,
    "font.family": "Computer Modern Roman",
    "font.size": 8
})
column_width = 246/72

directory = os.path.join(os.getcwd(), "data")


biased_probabilities = np.load(os.path.join(directory, "biased_probabilities.npy"))
channel_fidelity = np.load(os.path.join(directory, "channel_fidelities.npy"))
deformation_stats = np.load(os.path.join(directory, "deformation_stats.npy"))
mean_error_probability = np.load(os.path.join(directory, "mean_error_probabilities.npy"))
mean_error_probability_hastrup = np.load(os.path.join(directory, "mean_error_probabilities_hastrup.npy"))
target_scan = np.load(os.path.join(directory, "target_scan.npy"))


"""
Table I
"""
print(target_scan)

"""
Table II
"""
print(np.flip(deformation_stats,axis=1).round(3)*100)

"""
Table III
"""
avg_probs = np.mean(biased_probabilities, axis=1)
x0_probs = biased_probabilities[:,-2]
x1_probs = biased_probabilities[:,-1]

print(np.array([avg_probs,x0_probs,x1_probs]).T)

'''
Figure 1
pauli_maps_probs.pdf
'''
alpha = 3.5
loss = 0.05
xlim = 25
cutoff = xlim

c0 = 'lightsteelblue'
c1 = 'slategrey'

L_list = [1,2,3]
l_list = [0,1,2,3]

dmX0 = np.array([[1,1],[1,1]])/2

alphas = [a for a in range(cutoff+1)]

fig, axs = plt.subplots(3, 4, figsize=(15/2.54, 8.2/2.54), dpi=300)

for iL, L in enumerate(L_list):
    cat_loss_orders = np.diagonal(cat_lossy_discrete(dmX0, L, l_list[-1], alpha, loss, cutoff), axis1=1, axis2=2).real
    
    for il, l in enumerate(l_list):
        
        ax = axs[iL,il]
        
        ax.grid(True, 'major', 'x', color='lightgrey', linestyle='dotted')
        
        #colours mapped to |0> and |1>
        c_list = [c0] + [c1] * (L+1) + [c0] * (L)
        
        c = c_list
        ax.bar(alphas, cat_loss_orders[0], zorder=2, color=c, width=1)
        
        
        for pl in range(1,il+1):
            if pl > L:
                c = 'red'
            ax.bar(alphas, cat_loss_orders[pl], zorder=2, color=c, width=1, bottom=np.sum(cat_loss_orders[:pl],axis=0))
        
        ax.set_xlim(0,xlim)
        ax.set_ylim(0, np.max(cat_loss_orders)+0.05)
        
        ax.set_xticks(alphas, alphas)
        if iL != 2:
            ax.set_xticklabels([])
        else:
            xlabels = [i if i % 5 == 0 else (None) for i in range(0,cutoff+1)]
            xlabels[-1] = (None)
            ax.set_xticklabels(xlabels)
        
        ax.set_yticks([])
        
        if iL == 0:
            ax.set_title(f'$l={l}$')
        
        if (il == 0) and (iL == 1):
            ax.set_ylabel(r'Probability of $n$')
        if il == 3:
            ax.yaxis.set_label_position("right")
            ax.set_ylabel(f'$L = {L}$')

fig.text(0.5, 0.05, r'Photon number, $n$', ha='center')
plt.tight_layout()
plt.subplots_adjust(hspace=0.15, wspace=0.05, bottom=0.15)

plt.savefig("pauli_maps_probs.pdf")

plt.show()

'''
Figure 2 (left)
norm_overlap_mismatch.pdf
'''

L_list = [1,2,3]
alpha_list = np.linspace(0.1, 7.5, 149)
cutoffs = [Fock_cutoff_calc(alpha, 5) for alpha in alpha_list]

Rz_norms = np.array([[normalisation_constants(L, alpha) for L in L_list] for a, alpha in enumerate(alpha_list)])**0.5
Rz_norms_ratio = (Rz_norms[:,:,0]/Rz_norms[:,:,1]).real

Rx_norms = np.array([[Rx_norm(L, alpha) for L in L_list] for a, alpha in enumerate(alpha_list)])
Rx_overlaps = np.array([[Rx_codeword_overlap(L, alpha, Rx_norms[a,l]) for l, L in enumerate(L_list)] for a, alpha in enumerate(alpha_list)]).real


fig, ax = plt.subplots(2, figsize=(15/2.54/2,2.5), dpi=300)

ax[0].axhline(1, color='lightgrey', linestyle='dashed', linewidth=0.8)
ax[1].axhline(0, color='lightgrey', linestyle='dashed', linewidth=0.8)
ax[0].set_xticklabels([])

ax[0].text(x=-1, y=2, s='(a)')

ax[0].plot(alpha_list, 1/Rz_norms_ratio[:,0], linewidth=0.8, label=r'$L=1$')
ax[0].plot(alpha_list, 1/Rz_norms_ratio[:,1], linewidth=0.8, label=r'$L=2$')
ax[0].plot(alpha_list, 1/Rz_norms_ratio[:,2], linewidth=0.8, label=r'$L=3$')

ax[0].legend(loc='upper right', frameon=False, labelspacing=0.2, borderpad=0.2, handlelength=1)

ax[0].set_ylabel(r'$\mathcal{N}_1 / \mathcal{N}_0$')

ax[0].set_xlim(0,7.6)


ax[1].plot(alpha_list, Rx_overlaps[:,0], linewidth=0.8, label=r'$L=1$')
ax[1].plot(alpha_list, Rx_overlaps[:,1], linewidth=0.8, label=r'$L=2$')
ax[1].plot(alpha_list, Rx_overlaps[:,2], linewidth=0.8, label=r'$L=3$')

ax[1].set_xlim(0,7.6)

ax[1].set_xlabel(r'State amplitude, $\alpha$')
ax[1].set_ylabel(r'$\langle \tilde{0} \vert \tilde{1} \rangle_X$')

ax[1].set_yticks([0,1])

ax[1].text(x=-1, y=1, s='(b)')

plt.tight_layout()

plt.savefig("norm_overlap_mismatch.pdf")

plt.show()

'''
Figure 2 (right)
codeword_circle.pdf
'''

color_list = ['red','blue','green','orange']

alpha_list = np.linspace(0.5, 1.5, 3)
Rx_norms = np.array([Rx_norm(1, alpha) for a, alpha in enumerate(alpha_list)]).real
Rx_overlaps = np.array([Rx_codeword_overlap(1, alpha, Rx_norms[a]) for a, alpha in enumerate(alpha_list)]).real

color_list = ['red','blue','green','orange']

thetas0 = 2*np.arccos(((1 + Rx_overlaps)/2)**0.5)
thetas1 = -thetas0

fig, ax = plt.subplots(1, 2, figsize=(15/2.54/2,1.3), subplot_kw={'projection': 'polar'}, layout='constrained', dpi=300)

for th, thetas in enumerate(thetas0):
    t0 = thetas0[th]
    ax[1].plot([t0, t0], [0,1], color=color_list[th], linewidth=0.8, linestyle='dashed')
    ax[1].scatter(t0, 1, color=color_list[th], s=0.5)
    ax[1].text(t0, 1.05, r'$\vert \tilde{0} \rangle_X$', va='bottom')
    
    t1 = thetas1[th]
    ax[1].plot([t1, t1], [0,1], color=color_list[th], linewidth=0.8, linestyle='dashed')
    ax[1].scatter(t1, 1, color=color_list[th], s=0.5, label=r'$\alpha=$'+" "+str(alpha_list[th]))
    ax[1].text(t1, 1.05, r'$\vert \tilde{1} \rangle_X$', va='top')

ax[0].text(3.2*np.pi/4,1.4, r'(c)', va='bottom')
ax[1].text(3.2*np.pi/4,1.4, r'(d)', va='bottom')

fig.legend(loc=8, alignment='center', frameon=True, labelspacing=0.1, borderpad=0.2, handlelength=1, handletextpad=0.3, framealpha=0.5)

num = 200
r = np.full(num,1)
circ = np.linspace(0,2*np.pi,num)

ax[0].scatter(np.pi/2,1,color='black', s=0.5)
ax[0].text(np.pi/2,1.05, r'$\vert \tilde{0} \rangle_Z$', va='bottom')

ax[0].scatter(3*np.pi/2,1,color='black', s=0.5)
ax[0].text(3*np.pi/2,1.05, r'$\vert \tilde{1} \rangle_Z$', va='top')

for i in range(2):

    ax[i].plot([0,np.pi],[1,1], color='black', linestyle='dashed', linewidth=0.8, zorder=0)
    ax[i].plot([-np.pi/2,np.pi/2],[1,1], color=['black','lightgrey'][i], linestyle='dashed', linewidth=0.8, zorder=0)

    ax[i].scatter(0,1,color='black', s=0.5)
    ax[i].scatter(np.pi,1,color='black', s=0.5)
    
    if i == 0:
        ax[i].text(0,1.05, r'$\vert \tilde{+} \rangle_Z$', ha='left')
        ax[i].text(np.pi,1.05, r'$\vert \tilde{-} \rangle_Z$', ha='right')
    else:
        ax[i].text(0,1.05, r'$\vert \tilde{+} \rangle_X$', ha='left')
        ax[i].text(np.pi,1.05, r'$\vert \tilde{-} \rangle_X$', ha='right')
    
    
    ax[i].plot(circ, r, color='lightgrey', linestyle='dashed', linewidth=0.8, zorder=0)
    
    ax[i].spines['polar'].set_visible(False)
    
    ax[i].set_rmax(1.1)
    ax[i].set_rticks([])  # Fewer radial ticks
    ax[i].set_xticks([])
    ax[i].set_rlabel_position(225)  # Move radial labels away from plotted line
    ax[i].grid(False)

plt.savefig("codeword_circle.pdf")

plt.show()

'''
Figure 4
pauli_maps_probs.pdf
'''

L_list = [1,2,3]
n_max = 20
alpha_min = 1
alpha_max = 8

Pmaps = np.array([composite_Pauli_maps(L, 0.1, 1, 20, 10) for L in L_list])

#probability map
n_max = 20
alpha = 2.5
Gamma = 0.1

dmX0 = np.array([[1,1],[1,1]])/2

prob_maps = []

for L in L_list:
    f1 = channel_tensor_f1(L, n_max)
    f1f2 = channel_tensor_f1f2(f1, alpha, 0)
    output_states = apply_channel(f1f2, dmX0)
    
    prob_maps += [np.trace(output_states, axis1=2, axis2=3).real]

prob_maps = np.array(prob_maps)

fig, axs = plt.subplots(3, 3, figsize=(12/2.54,4.8), dpi=300)

wr_cmap = ListedColormap(['white','tab:red'])
wb_cmap = ListedColormap(['white','tab:blue'])

cmaps = [wr_cmap, wb_cmap]

for i in range(3):
    for j in range(3):
        if j < 2:
            axs[i,j].pcolor(Pmaps[i,j], cmap=cmaps[j], edgecolors='k', linewidths=0.2, vmin=0)
        else:
            # np.max(prob_maps) ~ 0.06975
            prob_map = axs[i,j].pcolor(prob_maps[i], cmap='Purples', edgecolors='k', linewidths=0.2, vmin=0, vmax=0.07)
        axs[i,j].set_aspect('equal')
        if i < 2:
            axs[i,j].set_xticks([0,5,10,15,20])
            axs[i,j].set_xticklabels([])
        if j > 0:
            axs[i,j].set_yticks([0,5,10,15,20])
            axs[i,j].set_yticklabels([])
        
        if i == 2:
            axs[i,j].set_xticks([0,5,10,15,20])
            axs[i,j].set_xticklabels([0,5,10,15,20])

for i in range(3):
    axs[i,2].yaxis.set_label_position("right")
    axs[i,2].set_ylabel(f'$L = {i+1}$')

axs[0,0].set_title('$X$ errors, $f(n,m)$')
axs[0,1].set_title('$Z$ errors, $g(nm)$')
axs[0,2].set_title('Probability of $(n,m)$')

axs[1,0].set_ylabel(r'Photon measurement (mode one), $n$')
fig.text(0.525, 0.05, r'Photon measurement (mode two), $m$', ha='center')

plt.subplots_adjust(hspace=0.08, wspace=0.08, bottom=0.12)

plt.savefig("pauli_maps_probs.pdf")

plt.show()

'''
Figure 4, probability colorbar
colorbar.pdf
'''
fig = plt.figure(figsize=(1,1))
ax = fig.add_axes([0.05, 0.80, 0.1, 1])

cb = matplotlib.colorbar.ColorbarBase(ax, orientation='vertical', cmap='Purples', norm=matplotlib.colors.Normalize(0,0.07))

plt.savefig("colorbar.pdf", bbox_inches='tight')

plt.show()

'''
Figure 5
channel_fidelity.pdf
'''
letters = [['a','b','c'],['d','e','f']]

L_list = [1,2,3]
alpha_span = [0.1, 7.5, 75]
alpha_list = np.linspace(alpha_span[0], alpha_span[1], alpha_span[2])
loss_list = [0, 0.206, 0.684]
segments_list = [0, 1, 10, 100, 1000]

fig, ax = plt.subplots(3, 2, figsize=(15/2.54, 3.5), dpi=300)

for i in range(3):
    for j in range(2):
        ax[i,j].set_ylim(0.2, 1.05)
        ax[i,j].set_xlim(alpha_span[0]-0.1, alpha_span[1]+0.1)
        ax[i,j].text(x=0.1, y=0.85, s=f'({letters[j][i]})')
        ax[i,j].set_xticks([0,1,2,3,4,5,6,7])
        if i < 2:
            ax[i,j].set_xticklabels([])
        if j > 0:
            ax[i,j].set_yticklabels([])
            pass
            #ax[i,j].yaxis.set_ticks_position('none')

for i in range(3):
    for j in range(2):
        ax[i,j].plot(alpha_list, channel_fidelity[:,:,j,i].real.T, linewidth=0.8)

for i in range(3):
    for j in range(2):
        ax[i,j].axhline(y=1, color='lightgrey', linewidth=0.8, linestyle='dashed', zorder=0)
        ax[i,j].axhline(y=0.5, color='lightgrey', linewidth=0.8, linestyle='dashed', zorder=0)
        for l in range(3):
            mcf_max = np.max(channel_fidelity[l,:,j,i].real)
            mcf_max_at_alpha = alpha_list[np.argmax(channel_fidelity[l,:,j,i].real)]
            if np.argmax(channel_fidelity[l,:,j,i].real) != len(alpha_list) - 1:
                ax[i,j].axvline(x=mcf_max_at_alpha, color='lightgrey', linewidth=0.8, linestyle='dashed', zorder=0)

ax[1,0].set_ylabel('Channel fidelity, $F_C$')

ax[0,1].legend([f"$L = {L_list[i]}$" for i in range(3)], loc='upper right', frameon=False, labelspacing=0.2, borderpad=0.2, handlelength=1)

ax[0,0].set_title(r'$\Gamma = 1 \, \mathrm{dB}$')
ax[0,1].set_title(r'$\Gamma = 5 \, \mathrm{dB}$')

for i in range(3):
    ax[i,1].yaxis.set_label_position("right")
    ax[i,1].set_ylabel(f'$N = {segments_list[i+1]}$')

plt.tight_layout()
plt.subplots_adjust(hspace=0.2, wspace=0.05, bottom=0.15)

fig.text(0.45, 0.05, r'State amplitude, $\alpha$')

plt.savefig("channel_fidelity.pdf")

plt.show()

"""
Figure 6
MEP_compare.pdf
"""
loss_db_axis = (0, 1, 5)
N_axis = (0, 1, 10, 100, 1000)

alpha_min = 0.1
alpha_max = 5
alpha_points = 50

alpha_span = (alpha_min, alpha_max, alpha_points)

alpha_axis = np.linspace(alpha_min, alpha_max, alpha_points)

n_axes = len(loss_db_axis)
fig, axs = plt.subplots(1, n_axes, figsize=(1.75 * column_width, 2), tight_layout=True, dpi=300)

COLORS = ["red", "blue", "green", "orange", "purple"]

for i_loss, loss_db in enumerate(loss_db_axis):
    for i_N, N in enumerate(N_axis):
        axs[i_loss].plot(alpha_axis, mean_error_probability_hastrup[:,i_loss,i_N], label=f"$N={N}$", color=COLORS[i_N], linestyle='solid', linewidth=0.8)
        axs[i_loss].plot(alpha_axis, mean_error_probability[:,i_loss,i_N].real, color=COLORS[i_N], linestyle='dashed', linewidth=0.8)
    axs[i_loss].set_ylim(-0.01, 0.5)
    axs[i_loss].set_xlim(0, alpha_axis[-1])
    axs[i_loss].set_xticks([0,1,2,3,4,5])
    axs[i_loss].set_xticklabels([0,1,2,3,4,5])
    if i_loss != 0:
        axs[i_loss].set_yticklabels([])
        
    axs[i_loss].set_xlabel(r"$\alpha$")
    axs[i_loss].set_aspect(10)
    axs[i_loss].text(x=0.15, y=0.45, s=f'$\Gamma = {loss_db}$ dB')
    
axs[0].set_ylabel("Mean error probability, $p_{\mathrm{err}}$")
axs[2].legend(loc=(1.1,0), frameon=False, labelspacing=0.2, borderpad=0.2, handlelength=1)

plt.savefig("MEP_compare.pdf")

plt.show()