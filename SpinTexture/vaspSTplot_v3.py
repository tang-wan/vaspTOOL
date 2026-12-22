import numpy as np
import pyprocar as ppr
import matplotlib.pyplot as plt
from matplotlib import colors
from scipy.interpolate import griddata
from scipy.interpolate import RegularGridInterpolator

from STT_Tool import Process_Word as pw
from STT_Tool import Tools

color = Tools.ColorList()

# >>>>>>>>>> Info Block <<<<<<<<<< #
def _Info_():
    print("=====")
    print("We have the following methods:")
    methodList = (
        "Edit_interpolation_3DBand",
        "Read_band_contour",
        "Read_SpinData_projectionData",
        "Read_OrbitalData_projectionData",
        "Read_AtomData_projectionData",
        "Read_AtomCompData_projectionData",
        "kwargsList"
    )
    for name in methodList:
        pw(f"    {name}") 
    print("=====") 
# >>>>>>>>>> <<<<<<<<<< #

class procarSTplot_2D():
    def __init__(self, FilePath:str, fermiEnergy=0, PROCARtype='vasp', spin_mode='all'):
        """
        spin_mode: 'all', 'up', or 'down'. Determines which spins to process/plot for collinear calculations.
        """
        print(">>>>> pyprocar version <<<<<")
        print(ppr.__version__)
        print(">>>>> =============== <<<<<")
        print()
        
        self.parser = ppr.io.Parser(code=PROCARtype, dirpath=FilePath)
        self.spin_mode = spin_mode.lower()
        
        # Get the shape of raw band data (nkpoints, nbands, nspins)
        raw_bands = self.parser.ebs.bands
        n_spins = raw_bands.shape[2]
        
        if n_spins == 1:
            # Handle SOC or non-spin-polarized (Non-collinear or Non-spin-polarized)
            self.BandData = raw_bands[:, :, 0] - fermiEnergy
            self.nband = self.parser.ebs.nbands
        elif n_spins == 2:
            # Handle Collinear (CL) spin-polarized:
            # raw_bands[:, :, 0] is Spin Up
            # raw_bands[:, :, 1] is Spin Down
            spin_up = raw_bands[:, :, 0] - fermiEnergy
            spin_down = raw_bands[:, :, 1] - fermiEnergy
            
            if self.spin_mode == 'up':
                self.BandData = spin_up
                self.nband = self.parser.ebs.nbands
            elif self.spin_mode == 'down':
                self.BandData = spin_down
                self.nband = self.parser.ebs.nbands
            else:
                # We concatenate Spin Down bands after Spin Up, resulting in shape (nkpoints, nbands * 2)
                # Concatenate along axis=1 (nbands)
                self.BandData = np.concatenate((spin_up, spin_down), axis=1)
                # Since both spins are concatenated, total number of bands is doubled
                self.nband = self.parser.ebs.nbands * 2
        else:
            raise ValueError(f"Unexpected spin dimension: {n_spins}")

        self.kpointsData = self.parser.ebs.kpoints_cartesian
        self.kpointsData = self.kpointsData * (2 * np.pi)   # Normalize to Lise's result

        # nkpoint is not affected by spin and remains unchanged
        self.nkpoint = self.parser.ebs.nkpoints
        
        self.table = """
+-------+-----+------+------+------+------+------+------+------+------+
|n-lm   |  0  |   1  |  2   |   3  |   4  |   5  |   6  |   7  |   8  |
+=======+=====+======+======+======+======+======+======+======+======+
|-1(tot)|  s  |  py  |  pz  |  px  | dxy  | dyz  | dz2  | dxz  |x2-y2 |
+-------+-----+------+------+------+------+------+------+------+------+
"""

        Tools.Check_out_Word("#>>>>> Loading band data format <<<<<#")
        Tools.Process_Word("# =====")
        print(f"The shape of the band data: {np.shape(self.BandData)}")
        print(f"There are {self.nband} bands of each kpoint")
        print(f"There are {self.nkpoint} kpoints of each band")

        # ----------------- Declare all plotting settings as instance attributes ----------------- #
        self.kwargsList()        
    
# ==========
    def Edit_interpolation_3DBand(self, wanted_E, point_num=200):
        self.wanted_E  = wanted_E
        self.point_num = point_num
        
        # ----------------- Part 1: Check which band passes through "wanted_E" ----------------- #
        inBounded_Bandindex = np.where(
                        np.logical_and(self.BandData.min(axis=0) < wanted_E, self.BandData.max(axis=0) > wanted_E)
                        )
        inBounded_Band = self.BandData.transpose()[inBounded_Bandindex[0]]
        self.inBounded_Band      = inBounded_Band
        self.inBounded_Bandindex = inBounded_Bandindex

        Tools.Check_out_Word("#>>>>> create interpolation <<<<<#")
        Tools.Process_Word("# =====")
        print(f"The band passes through {len(inBounded_Bandindex[0])} bands: {inBounded_Bandindex[0]}")

        if len(inBounded_Bandindex[0]) == 0:
            raise RuntimeError(f'Found no bands with energy = {wanted_E}')
        
        # ----------------- Part 2: Interpolate the 3D band data ----------------- #
        kx = self.kpointsData[:, 0]
        ky = self.kpointsData[:, 1]

        BANDoutput_3D_Original = (kx, ky, self.BandData.transpose()[inBounded_Bandindex[0]])
        
        new_kx, new_ky = np.meshgrid(np.linspace(np.min(kx), np.max(kx), point_num),
                                     np.linspace(np.min(ky), np.max(ky), point_num),
                                     indexing='ij')
        
        new_BandEnergy = np.array([])
        for Old_Band in inBounded_Band:
            new_BandEnergy = np.append(new_BandEnergy, 
                                       griddata((kx, ky), Old_Band, (new_kx, new_ky), method='cubic'))
                                       
        new_BandEnergy = new_BandEnergy.reshape(len(inBounded_Bandindex[0]), point_num, point_num)

        BANDoutput_3D = (new_kx, new_ky, new_BandEnergy)
        
        self.new_kx, self.new_ky = new_kx, new_ky
        self.new_BandEnergy      = new_BandEnergy
        
        return BANDoutput_3D_Original, BANDoutput_3D

# ==========
    def Read_band_contour(self):
        wanted_E       = self.wanted_E
        new_kx, new_ky = self.new_kx, self.new_ky
        new_BandEnergy = self.new_BandEnergy
        
        Tools.Check_out_Word("#>>>>> Read band contour <<<<<#")
        Tools.Process_Word("# =====")
        
        # ----------------- Part 3: Finding the contour of the band structure ----------------- #
        Con_xData, Con_yData = [], []
        Con_Array = np.array([])
        for new_Band in new_BandEnergy:
            Con = plt.contour(new_kx, new_ky, new_Band, [wanted_E])
            Con_Array = np.append(Con_Array, Con)
            plt.axis("equal")
            plt.close()

            paths = Con.get_paths()
            if len(paths) > 0:
                path = paths[0]
                verts = path.vertices
                if path.codes is not None:
                    verts = verts.copy()
                    moveto_idx = np.where(path.codes == path.MOVETO)[0]
                    close_idx = np.where(path.codes == path.CLOSEPOLY)[0]
                    for c_i in close_idx:
                        start_i = moveto_idx[moveto_idx < c_i][-1]
                        verts[c_i] = verts[start_i]
                    split_idx = moveto_idx[moveto_idx > 0]
                    verts = np.insert(verts, split_idx, np.nan, axis=0)
                Con_xData.append(verts[:, 0])
                Con_yData.append(verts[:, 1])
            else:
                Con_xData.append(np.array([]))
                Con_yData.append(np.array([]))

        self.Con_xData, self.Con_yData = Con_xData, Con_yData
        self.Con_Array = Con_Array

        SToutput = (Con_xData, Con_yData)

        
        kwargs_plot1 = self.kwargs_line

        return SToutput, Con_Array, kwargs_plot1

# ==========
    def _interpolate_1D_projectData(self, projData_1D):
        inBounded_interpData = projData_1D[:, self.inBounded_Bandindex[0]]
        
        kx = self.kpointsData[:, 0]
        ky = self.kpointsData[:, 1]
        
        # ----------------- Part 4: Interpolate the projection band data tools ----------------- #
        interpData = []
        for num_B in range(inBounded_interpData.shape[1]):
            Con_xData = self.Con_xData[num_B]
            Con_yData = self.Con_yData[num_B]

            OldProj  = inBounded_interpData[:, num_B]
            gridData = griddata((kx, ky), OldProj, (Con_xData, Con_yData), method='cubic')
            interpData.append(gridData)
            
        return interpData

# ==========
    def kwargsList(self):
    # ----------------- Declare all plotting settings as instance attributes ----------------- #
        self.kwargs_line = dict(
            color='k',
            linewidth=0.5
        )
        
        self.kwargs_seismic = dict(
            s=50,
            marker='.',
            cmap='seismic',
            norm=colors.Normalize(-0.5, 0.5),
            # norm=colors.Normalize(-1, 1),
            alpha=1.0,
            edgecolor='none',
        )
        
        self.kwargs_blue = dict(
            s=50,
            marker='.',
            cmap='Blues',
            norm=colors.Normalize(0, 1),
            alpha=1.0,
            edgecolor='none',
        )
        
        self.kwargs_jet = dict(
            s=50,
            marker='.',
            cmap='jet',
            norm=colors.Normalize(-1, 1),
            alpha=1.0,
            edgecolor='none',
        )
    
        return self.kwargs_line, self.kwargs_seismic, self.kwargs_blue, self.kwargs_jet

# ==========
    def Read_SpinData_projectionData(self, spinList=(0,)):
        n_spins = self.parser.ebs.bands.shape[2]
        
        if n_spins == 1:
            spinData = self.parser.ebs.ebs_sum(atoms=None, orbitals=None, spins=spinList)
        elif n_spins == 2:
            # Handle Collinear situation based on spin_mode
            spinData_up = self.parser.ebs.ebs_sum(atoms=None, orbitals=None, spins=None)[:,:,0]
            spinData_down = self.parser.ebs.ebs_sum(atoms=None, orbitals=None, spins=None)[:,:,1]*(-1)
            
            if self.spin_mode == 'up':
                spinData = spinData_up
            elif self.spin_mode == 'down':
                spinData = spinData_down
            else:
                spinData = np.concatenate((spinData_up, spinData_down), axis=1)
        
        interpData = self._interpolate_1D_projectData(spinData)

        kwargs_spin = self.kwargs_seismic
        return interpData, kwargs_spin

# ==========
    def Read_OrbitalData_projectionData(self, orbitalList=None, table=0):
        n_spins = self.parser.ebs.bands.shape[2]
        
        if n_spins == 1:
            orbitalData = self.parser.ebs.ebs_sum(atoms=None, orbitals=orbitalList, spins=(0,))
        elif n_spins == 2:
            # Handle Collinear situation based on spin_mode
            orbitalData_up = self.parser.ebs.ebs_sum(atoms=None, orbitals=orbitalList, spins=None)[:,:,0]
            orbitalData_down = self.parser.ebs.ebs_sum(atoms=None, orbitals=orbitalList, spins=None)[:,:,1]*(-1)
            
            if self.spin_mode == 'up':
                orbitalData = orbitalData_up
            elif self.spin_mode == 'down':
                orbitalData = orbitalData_down
            else:
                orbitalData = np.concatenate((orbitalData_up, orbitalData_down), axis=1)
            
        interpData = self._interpolate_1D_projectData(orbitalData)
        
        kwargs_orbital = self.kwargs_blue
        if table:
            print(self.table)
            
        return interpData, kwargs_orbital

# ==========
    def Read_AtomData_projectionData(self, atomList=None):
        n_spins = self.parser.ebs.bands.shape[2]
        
        if n_spins == 1:
            atomData = self.parser.ebs.ebs_sum(atoms=atomList, orbitals=None, spins=(0,))
        elif n_spins == 2:
            # Handle Collinear situation based on spin_mode
            atomData_up = self.parser.ebs.ebs_sum(atoms=atomList, orbitals=None, spins=None)[:,:,0]
            atomData_down = self.parser.ebs.ebs_sum(atoms=atomList, orbitals=None, spins=None)[:,:,1]
            
            if self.spin_mode == 'up':
                atomData = atomData_up
            elif self.spin_mode == 'down':
                atomData = atomData_down
            else:
                atomData = np.concatenate((atomData_up, atomData_down), axis=1)
            
        interpData = self._interpolate_1D_projectData(atomData)
        
        kwargs_atom = self.kwargs_blue
        return interpData, kwargs_atom

# ==========
    def Read_AtomCompData_projectionData(self, atomList1:list, atomList2:list, type="1-2"):
        n_spins = self.parser.ebs.bands.shape[2]
        
        # Read data of Atom1 and Atom2 respectively, and handle dimensionality logic
        if n_spins == 1:
            atomData1 = self.parser.ebs.ebs_sum(atoms=atomList1, orbitals=None, spins=(0,))
            atomData2 = self.parser.ebs.ebs_sum(atoms=atomList2, orbitals=None, spins=(0,))
        elif n_spins == 2:
            atomData1_up = self.parser.ebs.ebs_sum(atoms=atomList1, orbitals=None, spins=None)[:,:,0]
            atomData1_down = self.parser.ebs.ebs_sum(atoms=atomList1, orbitals=None, spins=None)[:,:,1]
            atomData2_up = self.parser.ebs.ebs_sum(atoms=atomList2, orbitals=None, spins=None)[:,:,0]
            atomData2_down = self.parser.ebs.ebs_sum(atoms=atomList2, orbitals=None, spins=None)[:,:,1]
            
            if self.spin_mode == 'up':
                atomData1 = atomData1_up
                atomData2 = atomData2_up
            elif self.spin_mode == 'down':
                atomData1 = atomData1_down
                atomData2 = atomData2_down
            else:
                atomData1 = np.concatenate((atomData1_up, atomData1_down), axis=1)
                atomData2 = np.concatenate((atomData2_up, atomData2_down), axis=1)
        
        # Calculate the difference between the two atoms
        if type == "1-2":
            atomData = atomData1 - atomData2
        elif type == "2-1":
            atomData = atomData2 - atomData1
        else:
            Tools.Check_out_Word("No this kind of type")
            
        interpData = self._interpolate_1D_projectData(atomData)
        
        kwargs_atomcomp = self.kwargs_jet
        return interpData, kwargs_atomcomp

# ==========
    def Plot_projectTools(self, PlotData, kwargs_plot1:dict, kwargs_plot2:dict, Title:str, 
                          yboundary=None, xboundary=None):
        xData = self.Con_xData
        yData = self.Con_yData
        
        # ---------------
        plt.figure(figsize=(6, 5))
        plt.title(Title)
        
        for i, proj in enumerate(PlotData):
            plt.plot(xData[i], yData[i], **kwargs_plot1)
            plt.scatter(xData[i], yData[i], c=proj, **kwargs_plot2)
            
        # plt.axis("scaled")
        plt.axis("equal")
        
        if xboundary is not None:
            plt.xlim(xboundary[0], xboundary[1])
        if yboundary is not None:
            plt.ylim(yboundary[0], yboundary[1])
            
        plt.colorbar()
        plt.show()

class procarSTplot_3D():
    def __init__(self, FilePath:str, fermiEnergy=0, PROCARtype='vasp', spin_mode='all'):
        """
        spin_mode: 'all', 'up', or 'down'. Determines which spins to process/plot for collinear calculations.
        """
        print(">>>>> pyprocar version <<<<<")
        print(ppr.__version__)
        print(">>>>> =============== <<<<<")
        print()
        
        self.parser = ppr.io.Parser(code=PROCARtype, dirpath=FilePath)
        self.spin_mode = spin_mode.lower()
        
        # Get the shape of raw band data (nkpoints, nbands, nspins)
        raw_bands = self.parser.ebs.bands
        n_spins = raw_bands.shape[2]
        self.n_spins = n_spins

        print(np.shape(raw_bands))        
        if n_spins == 1:
            # Handle SOC or non-spin-polarized (Non-collinear or Non-spin-polarized)
            self.BandData = raw_bands[:, :, 0] - fermiEnergy
            self.nband = self.parser.ebs.nbands
        elif n_spins == 2:
            # Handle Collinear (CL) spin-polarized:
            # raw_bands[:, :, 0] is Spin Up
            # raw_bands[:, :, 1] is Spin Down
            spin_up = raw_bands[:, :, 0] - fermiEnergy
            spin_down = raw_bands[:, :, 1] - fermiEnergy
            
            if self.spin_mode == 'up':
                self.BandData = spin_up
                self.nband = self.parser.ebs.nbands
            elif self.spin_mode == 'down':
                self.BandData = spin_down
                self.nband = self.parser.ebs.nbands
            else:
                # We concatenate Spin Down bands after Spin Up, resulting in shape (nkpoints, nbands * 2)
                # Concatenate along axis=1 (nbands)
                self.BandData = np.concatenate((spin_up, spin_down), axis=1)
                # Since both spins are concatenated, total number of bands is doubled
                self.nband = self.parser.ebs.nbands * 2
        else:
            raise ValueError(f"Unexpected spin dimension: {n_spins}")

        self.kpointsData = self.parser.ebs.kpoints_cartesian
        self.kpointsData = self.kpointsData * (2 * np.pi)   # Normalize to Lise's result

        # nkpoint is not affected by spin and remains unchanged
        self.nkpoint = self.parser.ebs.nkpoints
        
        self.table = """
+-------+-----+------+------+------+------+------+------+------+------+
|n-lm   |  0  |   1  |  2   |   3  |   4  |   5  |   6  |   7  |   8  |
+=======+=====+======+======+======+======+======+======+======+======+
|-1(tot)|  s  |  py  |  pz  |  px  | dxy  | dyz  | dz2  | dxz  |x2-y2 |
+-------+-----+------+------+------+------+------+------+------+------+
"""

        Tools.Check_out_Word("#>>>>> Loading band data format <<<<<#")
        Tools.Process_Word("# =====")
        print(f"The shape of the band data: {np.shape(self.BandData)}")
        print(f"There are {self.nband} bands of each kpoint")
        print(f"There are {self.nkpoint} kpoints of each band")
        
        # ----------------- Declare all plotting settings as instance attributes ----------------- #
        self.kwargsList()
        
# ==========
    def Edit_interpolation_3DBand(self, wanted_kz, wanted_E, point_num=200):
        self.wanted_kz = wanted_kz
        self.wanted_E  = wanted_E
        self.point_num = point_num
        
        # ----------------- Part 1: Check which band passes through "wanted_E" ----------------- #
        inBounded_Bandindex = np.where(
                        np.logical_and(self.BandData.min(axis=0) < wanted_E, self.BandData.max(axis=0) > wanted_E)
                        )
        Load_inBounded_Band = self.BandData.transpose()[inBounded_Bandindex[0]]
        # print(np.shape(Load_inBounded_Band)) # (Num of Band, Num of k-grid)

        self.Load_inBounded_Band = Load_inBounded_Band
        self.inBounded_Bandindex = inBounded_Bandindex

        Tools.Check_out_Word("#>>>>> create interpolation <<<<<#")
        Tools.Process_Word("# =====")
        print(f"The band passes through {len(inBounded_Bandindex[0])} bands: {inBounded_Bandindex[0]}")

        if len(inBounded_Bandindex[0]) == 0:
            raise RuntimeError(f'Found no bands with energy = {wanted_E}')
        
        # ----------------- Part 2: Interpolate the 3D band data ----------------- #
        Load_kx = np.round(self.kpointsData[:, 0], 4) # Nx*Ny*Nz
        Load_ky = np.round(self.kpointsData[:, 1], 4) # Nx*Ny*Nz
        Load_kz = np.round(self.kpointsData[:, 2], 4) # Nx*Ny*Nz
        kz_type = np.unique(Load_kz)
        # Tools.Process_Word("# =====")
        # print("The calculated kz are:")
        # print(kz_type)

        # ----- Adding the mask for same kz -----
        kx = Load_kx[Load_kz==wanted_kz]
        ky = Load_ky[Load_kz==wanted_kz]
        inBounded_Band = Load_inBounded_Band[:, Load_kz==wanted_kz]
        # ---------------------------------------
        BANDoutput_3D_Original = (kx, ky, inBounded_Band)
        
        # new_kx, new_ky = np.meshgrid(np.linspace(np.min(kx), np.max(kx), point_num),
        #                              np.linspace(np.min(ky), np.max(ky), point_num),
        #                              indexing='ij')
        
        # new_BandEnergy = np.array([])
        # for Old_Band in inBounded_Band:
        #     new_BandEnergy = np.append(new_BandEnergy, 
        #                                griddata((kx, ky), Old_Band, (new_kx, new_ky), method='cubic'))
                                       
        # new_BandEnergy = new_BandEnergy.reshape(len(inBounded_Bandindex[0]), point_num, point_num)

        # ===== 修改處開始：改用對稱的正交網格內插取代 griddata 三角剖分 =====
        ux = np.unique(kx)
        uy = np.unique(ky)
        new_kx, new_ky = np.meshgrid(np.linspace(ux.min(), ux.max(), point_num),
                                     np.linspace(uy.min(), uy.max(), point_num),
                                     indexing='ij')

        if len(ux) * len(uy) == len(kx):
            sort_idx = np.lexsort((ky, kx))
            eval_pts = np.column_stack([new_kx.ravel(), new_ky.ravel()])
            interp_list = []
            for Old_Band in inBounded_Band:
                E_grid = Old_Band[sort_idx].reshape(len(ux), len(uy))
                # RegularGridInterpolator 的 'cubic' 為張量積樣條內插，嚴格保持上下左右鏡像對稱
                rgi = RegularGridInterpolator((ux, uy), E_grid, method='cubic')
                interp_list.append(rgi(eval_pts).reshape(point_num, point_num))
            new_BandEnergy = np.array(interp_list)
        else:
            # 若未來傳入非規則矩形網格，自動退回原本的 griddata
            new_BandEnergy = np.array([
                griddata((kx, ky), Old_Band, (new_kx, new_ky), method='cubic')
                for Old_Band in inBounded_Band
            ])
        # ===== 修改處結束 =====

        BANDoutput_3D = (new_kx, new_ky, new_BandEnergy)
        
        self.new_kx, self.new_ky = new_kx, new_ky
        self.new_BandEnergy      = new_BandEnergy
        
        return BANDoutput_3D_Original, BANDoutput_3D, kz_type

# ==========
    def Read_band_contour(self):
        wanted_E       = self.wanted_E
        new_kx, new_ky = self.new_kx, self.new_ky
        new_BandEnergy = self.new_BandEnergy
        
        Tools.Check_out_Word("#>>>>> Read band contour <<<<<#")
        Tools.Process_Word("# =====")
        
        # ----------------- Part 3: Finding the contour of the band structure ----------------- #
        Con_xData, Con_yData = [], []
        Con_Array = np.array([])
        fig_tmp, ax_tmp = plt.subplots()
        for new_Band in new_BandEnergy:
            Con = plt.contour(new_kx, new_ky, new_Band, [wanted_E])
            Con_Array = np.append(Con_Array, Con)
            plt.axis("equal")

            paths = Con.get_paths()
            if len(paths) > 0:
                path = paths[0]
                verts = path.vertices
                if path.codes is not None:
                    verts = verts.copy()
                    moveto_idx = np.where(path.codes == path.MOVETO)[0]
                    close_idx = np.where(path.codes == path.CLOSEPOLY)[0]
                    for c_i in close_idx:
                        start_i = moveto_idx[moveto_idx < c_i][-1]
                        verts[c_i] = verts[start_i]
                    split_idx = moveto_idx[moveto_idx > 0]
                    verts = np.insert(verts, split_idx, np.nan, axis=0)
                Con_xData.append(verts[:, 0])
                Con_yData.append(verts[:, 1])
            else:
                Con_xData.append(np.array([]))
                Con_yData.append(np.array([]))
                paths = Con.get_paths()

        plt.close(fig_tmp)

        self.Con_xData, self.Con_yData = Con_xData, Con_yData
        self.Con_Array = Con_Array

        SToutput = (Con_xData, Con_yData)

        
        kwargs_plot1 = self.kwargs_line

        return SToutput, Con_Array, kwargs_plot1

# ==========
    def _interpolate_1D_projectData(self, projData_1D):
        wanted_kz = self.wanted_kz
    
        Load_kx = np.round(self.kpointsData[:, 0], 4) # Nx*Ny*Nz
        Load_ky = np.round(self.kpointsData[:, 1], 4) # Nx*Ny*Nz
        Load_kz = np.round(self.kpointsData[:, 2], 4) # Nx*Ny*Nz
        kz_type = np.unique(Load_kz)
        # ----- Adding the mask for same kz -----
        kx = Load_kx[Load_kz==wanted_kz]
        ky = Load_ky[Load_kz==wanted_kz]
        inBounded_interpData = projData_1D[:, self.inBounded_Bandindex[0]]
        inBounded_interpData = inBounded_interpData[Load_kz==wanted_kz,:] # (nkpoints, nbands, 1) or (nkpoints, nbands, 2)
        
        # ----------------- Part 4: Interpolate the projection band data tools ----------------- #
        # interpData = []
        # for num_B in range(inBounded_interpData.shape[1]):
        #     Con_xData = self.Con_xData[num_B]
        #     Con_yData = self.Con_yData[num_B]

        #     OldProj  = inBounded_interpData[:, num_B].ravel()
        #     gridData = griddata((kx, ky), OldProj, (Con_xData, Con_yData), method='cubic')
        #     interpData.append(gridData)
        # ===== 修改處開始：改用對稱的正交網格內插取代 griddata 三角剖分 =====
        ux = np.unique(kx)
        uy = np.unique(ky)
        is_regular_grid = (len(ux) * len(uy) == len(kx)) and (len(kx) > 0)
        if is_regular_grid:
            sort_idx = np.lexsort((ky, kx))

        interpData = []
        for num_B in range(inBounded_interpData.shape[1]):
            Con_xData = self.Con_xData[num_B]
            Con_yData = self.Con_yData[num_B]
            if len(Con_xData) == 0:
                interpData.append(np.array([]))
                continue

            OldProj = inBounded_interpData[:, num_B].ravel()
            if is_regular_grid:
                proj_grid = OldProj[sort_idx].reshape(len(ux), len(uy))
                # RegularGridInterpolator 的 'cubic' 為張量積樣條內插，嚴格保持上下左右鏡像對稱
                rgi = RegularGridInterpolator(
                    (ux, uy), proj_grid, method='cubic',
                    bounds_error=False, fill_value=np.nan
                )
                eval_pts = np.column_stack([Con_xData, Con_yData])
                gridData = rgi(eval_pts)
            else:
                # 若未來傳入非規則矩形網格，自動退回原本的 griddata
                gridData = griddata((kx, ky), OldProj, (Con_xData, Con_yData), method='cubic')

            interpData.append(gridData)
        # ===== 修改處結束 =====

        return interpData

# ==========
    def kwargsList(self):
        # ----------------- Declare all plotting settings as instance attributes ----------------- #
        self.kwargs_line = dict(
            color='k',
            linewidth=0.5
        )
        
        self.kwargs_seismic = dict(
            s=50,
            marker='.',
            cmap='seismic',
            norm=colors.Normalize(-0.5, 0.5),
            # norm=colors.Normalize(-1, 1),
            alpha=1.0,
            edgecolor='none',
        )
        
        self.kwargs_blue = dict(
            s=50,
            marker='.',
            cmap='Blues',
            norm=colors.Normalize(0, 1),
            alpha=1.0,
            edgecolor='none',
        )
        
        self.kwargs_jet = dict(
            s=50,
            marker='.',
            cmap='jet',
            norm=colors.Normalize(-1, 1),
            alpha=1.0,
            edgecolor='none',
        )
    
        return self.kwargs_line, self.kwargs_seismic, self.kwargs_blue, self.kwargs_jet

# ==========
    def Read_SpinData_projectionData(self, spinList=(3,)):
        n_spins = self.n_spins
        
        if n_spins == 1:
            spinData = self.parser.ebs.ebs_sum(atoms=None, orbitals=None, spins=spinList)
        elif n_spins == 2:
            # Handle Collinear situation based on spin_mode
            spinData_up = self.parser.ebs.ebs_sum(atoms=None, orbitals=None, spins=None)[:,:,0]
            spinData_down = self.parser.ebs.ebs_sum(atoms=None, orbitals=None, spins=None)[:,:,1]*(-1)
            
            if self.spin_mode == 'up':
                spinData = spinData_up
            elif self.spin_mode == 'down':
                spinData = spinData_down
            else:
                spinData = np.concatenate((spinData_up, spinData_down), axis=1)
        
        interpData = self._interpolate_1D_projectData(spinData)

        kwargs_spin = self.kwargs_seismic
        return interpData, kwargs_spin

# ==========
    def Read_OrbitalData_projectionData(self, orbitalList=None, table=0):
        n_spins = self.n_spins
        
        if n_spins == 1:
            orbitalData = self.parser.ebs.ebs_sum(atoms=None, orbitals=orbitalList, spins=(0,))
            kwargs_orbital = self.kwargs_blue
        elif n_spins == 2:
            # Handle Collinear situation based on spin_mode
            orbitalData_up = self.parser.ebs.ebs_sum(atoms=None, orbitals=orbitalList, spins=None)[:,:,0]
            orbitalData_down = self.parser.ebs.ebs_sum(atoms=None, orbitals=orbitalList, spins=None)[:,:,1]*(-1)
            
            if self.spin_mode == 'up':
                orbitalData = orbitalData_up
            elif self.spin_mode == 'down':
                orbitalData = orbitalData_down
            else:
                orbitalData = np.concatenate((orbitalData_up, orbitalData_down), axis=1)
            kwargs_orbital = self.kwargs_seismic
            
        interpData = self._interpolate_1D_projectData(orbitalData)
    
        if table:
            print(self.table)
            
        return interpData, kwargs_orbital

# ==========
    def Read_AtomData_projectionData(self, atomList=None):
        n_spins = self.n_spins
        
        if n_spins == 1:
            atomData = self.parser.ebs.ebs_sum(atoms=atomList, orbitals=None, spins=(0,))
        elif n_spins == 2:
            # Handle Collinear situation based on spin_mode
            atomData_up = self.parser.ebs.ebs_sum(atoms=atomList, orbitals=None, spins=None)[:,:,0]
            atomData_down = self.parser.ebs.ebs_sum(atoms=atomList, orbitals=None, spins=None)[:,:,1]
            
            if self.spin_mode == 'up':
                atomData = atomData_up
            elif self.spin_mode == 'down':
                atomData = atomData_down
            else:
                atomData = np.concatenate((atomData_up, atomData_down), axis=1)
            
        interpData = self._interpolate_1D_projectData(atomData)
        
        kwargs_atom = self.kwargs_blue
        return interpData, kwargs_atom

# ==========
    def Read_AtomCompData_projectionData(self, atomList1:list, atomList2:list, type="1-2"):
        n_spins = self.n_spins
        
        # Read data of Atom1 and Atom2 respectively, and handle dimensionality logic
        if n_spins == 1:
            atomData1 = self.parser.ebs.ebs_sum(atoms=atomList1, orbitals=None, spins=(0,))
            atomData2 = self.parser.ebs.ebs_sum(atoms=atomList2, orbitals=None, spins=(0,))
        elif n_spins == 2:
            atomData1_up = self.parser.ebs.ebs_sum(atoms=atomList1, orbitals=None, spins=None)[:,:,0]
            atomData1_down = self.parser.ebs.ebs_sum(atoms=atomList1, orbitals=None, spins=None)[:,:,1]
            atomData2_up = self.parser.ebs.ebs_sum(atoms=atomList2, orbitals=None, spins=None)[:,:,0]
            atomData2_down = self.parser.ebs.ebs_sum(atoms=atomList2, orbitals=None, spins=None)[:,:,1]
            
            if self.spin_mode == 'up':
                atomData1 = atomData1_up
                atomData2 = atomData2_up
            elif self.spin_mode == 'down':
                atomData1 = atomData1_down
                atomData2 = atomData2_down
            else:
                atomData1 = np.concatenate((atomData1_up, atomData1_down), axis=1)
                atomData2 = np.concatenate((atomData2_up, atomData2_down), axis=1)
        
        # Calculate the difference between the two atoms
        if type == "1-2":
            atomData = atomData1 - atomData2
        elif type == "2-1":
            atomData = atomData2 - atomData1
        else:
            Tools.Check_out_Word("No this kind of type")
            raise ValueError(f"Unsupported type: {type}. Use '1-2' or '2-1'.")
            
        interpData = self._interpolate_1D_projectData(atomData)
        
        kwargs_atomcomp = self.kwargs_jet
        return interpData, kwargs_atomcomp

# ==========
    def Plot_projectTools(self, PlotData, kwargs_plot1:dict, kwargs_plot2:dict, Title:str, 
                          yboundary=None, xboundary=None
                          ):
        xData = self.Con_xData
        yData = self.Con_yData
        
        # ---------------
        plt.figure(figsize=(6, 5))
        plt.title(Title)
        
        for i, proj in enumerate(PlotData):
            plt.plot(xData[i], yData[i], **kwargs_plot1)
            plt.scatter(xData[i], yData[i], c=proj, **kwargs_plot2)
            
        # plt.axis("scaled")
        plt.axis("equal")
        
        if xboundary is not None:
            plt.xlim(xboundary[0], xboundary[1])
        if yboundary is not None:
            plt.ylim(yboundary[0], yboundary[1])
            
        plt.colorbar()
        plt.show()

        