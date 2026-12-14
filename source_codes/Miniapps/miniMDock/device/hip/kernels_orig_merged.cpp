/* ************************************************************************** */
/* ATTENTION: THIS IS A SINGLE UNIFIED FILE - NOT MULTIPLE SEPARATE FILES    */
/* All code below is part of one continuous implementation (~2,400 lines)    */
/* When modifying this file, ALL sections must be regenerated completely.    */
/* ************************************************************************** */


/*

miniMDock is a miniapp of the GPU version of AutoDock 4.2 running a Lamarckian Genetic Algorithm
Copyright (C) 2017 TU Darmstadt, Embedded Systems and Applications Group, Germany. All rights reserved.
For some of the code, Copyright (C) 2019 Computational Structural Biology Center, the Scripps Research Institute.

AutoDock is a Trade Mark of the Scripps Research Institute.

This library is free software; you can redistribute it and/or
modify it under the terms of the GNU Lesser General Public
License as published by the Free Software Foundation; either
version 2.1 of the License, or (at your option) any later version.

This library is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public
License along with this library; if not, write to the Free Software
Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA

*/


/*
 * UNIFIED MINIMDOCK KERNEL - SINGLE FILE VERSION (HIP)
 * This file contains all kernel implementations merged into a single unit.
 * IMPORTANT: This is a SINGLE, MONOLITHIC code file. All code sections are 
 * interdependent and must be regenerated together as one complete unit.
 * DO NOT treat sections as separate files - this is ONE continuous codebase.
 */

#include <cstdint>
#include <cassert>
#include "defines.h"
#include "calcenergy.h"
#include "GpuData.h"
#include "hip/hip_runtime.h"
/*
__device__ inline uint64_t llitoulli(int64_t l)
{
    uint64_t u;
    asm("mov.b64    %0, %1;" : "=l"(u) : "l"(l));
    return u;
}

__device__ inline int64_t ullitolli(uint64_t u)
{
    int64_t l;
    asm("mov.b64    %0, %1;" : "=l"(l) : "l"(u));
    return l;
}
*/

#define WARPMINIMUMEXCHANGE(tgx, v0, k0, mask) \
    { \
        float v1    = v0; \
        int k1      = k0; \
        int otgx    = tgx ^ mask; \
        float v2    = __shfl( v0, otgx); \
        int k2      = __shfl( k0, otgx); \
        int flag    = ((v1 < v2) ^ (tgx > otgx)) && (v1 != v2); \
        k0          = flag ? k1 : k2; \
        v0          = flag ? v1 : v2; \
    }

#define WARPMINIMUM2(tgx, v0, k0) \
    WARPMINIMUMEXCHANGE(tgx, v0, k0, 1) \
    WARPMINIMUMEXCHANGE(tgx, v0, k0, 2) \
    WARPMINIMUMEXCHANGE(tgx, v0, k0, 4) \
    WARPMINIMUMEXCHANGE(tgx, v0, k0, 8) \
    WARPMINIMUMEXCHANGE(tgx, v0, k0, 16) \
    WARPMINIMUMEXCHANGE(tgx, v0, k0, 32)   

#define REDUCEINTEGERSUM(value, pAccumulator) \
    if (hipThreadIdx_x == 0) \
    { \
        *pAccumulator = 0; \
    } \
    __threadfence(); \
    __syncthreads(); \
    if (__any(value != 0)) \
    { \
        uint32_t tgx            = hipThreadIdx_x & cData.warpmask; \
        value                  += __shfl( value, tgx ^ 1); \
        value                  += __shfl( value, tgx ^ 2); \
        value                  += __shfl( value, tgx ^ 4); \
        value                  += __shfl( value, tgx ^ 8); \
        value                  += __shfl( value, tgx ^ 16); \
        value                  += __shfl( value, tgx ^ 32); \
        if (tgx == 0) \
        { \
            atomicAdd(pAccumulator, value); \
        } \
    } \
    __threadfence(); \
    __syncthreads(); \
    value = *pAccumulator; \
    __syncthreads();


#define ATOMICADDF32(pAccumulator, value) atomicAdd(pAccumulator, (value))
#define ATOMICSUBF32(pAccumulator, value) atomicAdd(pAccumulator, -(value))
#ifdef REPRO
// This reduction implementation is slower, but ensures the sum is in a specific order to maintain bitwise reproducibility
#define REDUCEFLOATSUM(value, pAccumulator) \
    if (hipThreadIdx_x == 0) \
    { \
        *pAccumulator = 0; \
    } \
    for (int i_red=0; i_red< hipBlockDim_x; i_red++){ \
        __threadfence(); \
        __syncthreads(); \
        if (i_red == hipThreadIdx_x) *pAccumulator += value; \
    } \
    __threadfence(); \
    __syncthreads(); \
    value = (float)(*pAccumulator); \
    __syncthreads();
#else
// This reduction implementation is faster
#define REDUCEFLOATSUM(value, pAccumulator) \
    if (hipThreadIdx_x == 0) \
    { \
        *pAccumulator = 0; \
    } \
    __threadfence(); \
    __syncthreads(); \
    if (__any(value != 0.0f)) \
    { \
        uint32_t tgx            = hipThreadIdx_x & cData.warpmask; \
        value                  += __shfl( value, tgx ^ 1); \
        value                  += __shfl( value, tgx ^ 2); \
        value                  += __shfl( value, tgx ^ 4); \
        value                  += __shfl( value, tgx ^ 8); \
        value                  += __shfl( value, tgx ^ 16); \
        value                  += __shfl( value, tgx ^ 32); \
        if (tgx == 0) \
        { \
            atomicAdd(pAccumulator, value); \
        } \
    } \
    __threadfence(); \
    __syncthreads(); \
    value = (float)(*pAccumulator); \
    __syncthreads();

#endif


//static
 __constant__ GpuData cData;
static GpuData cpuData;

void SetKernelsGpuData(GpuData* pData)
{
    hipError_t status;
    status = hipMemcpyToSymbol(cData, pData, sizeof(GpuData), 0, hipMemcpyHostToDevice);
    RTERROR(status, "SetKernelsGpuData copy to cData failed");
    memcpy(&cpuData, pData, sizeof(GpuData));
}

void GetKernelsGpuData(GpuData* pData)
{
    hipError_t status;
    status = hipMemcpyFromSymbol(pData, cData, sizeof(GpuData));
    RTERROR(status, "GetKernelsGpuData copy From cData failed");
}


/* ============================================================================
 * CONTINUATION OF UNIFIED FILE - This is still the same single file
 * All sections above and below are part of one continuous implementation
 * ============================================================================ */
 
// ============================================================================
// SECTION: Energy Calculation - Intermolecular and Intramolecular Energy
// (Part of unified kernel file - continuous code, not a separate file)
// Computes ligand-receptor interaction energies and internal ligand energies
// ============================================================================

//#define DEBUG_ENERGY_KERNEL

// No needed to be included as all kernel sources are stringified
#define invpi2 1.0f/(PI_TIMES_2)

__forceinline__ __device__ float fmod_pi2(float x)
{
	return x-(int)(invpi2*x)*PI_TIMES_2;
}

#define fast_acos_a  9.78056e-05f
#define fast_acos_b -0.00104588f
#define fast_acos_c  0.00418716f
#define fast_acos_d -0.00314347f
#define fast_acos_e  2.74084f
#define fast_acos_f  0.370388f
#define fast_acos_o -(fast_acos_a+fast_acos_b+fast_acos_c+fast_acos_d)

__forceinline__ __device__ float fast_acos(float cosine)
{
	float x=fabs(cosine);
	float x2=x*x;
	float x3=x2*x;
	float x4=x3*x;
	float ac=(((fast_acos_o*x4+fast_acos_a)*x3+fast_acos_b)*x2+fast_acos_c)*x+fast_acos_d+
		 fast_acos_e*sqrt(2.0f-sqrt(2.0f+2.0f*x))-fast_acos_f*sqrt(2.0f-2.0f*x);
	return copysign(ac,cosine) + (cosine<0.0f)*PI_FLOAT;
}

__forceinline__ __device__ float4 cross(float3& u, float3& v)
{
    float4 result;
    result.x = u.y * v.z - v.y * u.z;
    result.y = v.x * u.z - u.x * v.z;
    result.z = u.x * v.y - v.x * u.y;
    result.w = 0.0f;
    return result;
}

__forceinline__ __device__ float4 cross(float4& u, float4& v)
{
    float4 result;
    result.x = u.y * v.z - v.y * u.z;
    result.y = v.x * u.z - u.x * v.z;
    result.z = u.x * v.y - v.x * u.y;
    result.w = 0.0f;
    return result;
}

__forceinline__ __device__ float4 quaternion_multiply(float4 a, float4 b)
{
	float4 result = { a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, // x
			  a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, // y
			  a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, // z
			  a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z }; // w
	return result;
}
__forceinline__ __device__ float4 quaternion_rotate(float4 v, float4 rot)
{
	float4 result;
	
	float4 z = cross(rot,v);
    z.x *= 2.0f;
    z.y *= 2.0f;
    z.z *= 2.0f;
    float4 c = cross(rot, z); 
    result.x = v.x + z.x * rot.w + c.x;
    result.y = v.y + z.y * rot.w + c.y;    
    result.z = v.z + z.z * rot.w + c.z;
    result.w = 0.0f;	
	return result;
}


// All related pragmas are in defines.h (accesible by host and device code)

__device__ void gpu_calc_energy(	    
    float* pGenotype,
    float& energy,
    int& run_id,
    float3* calc_coords,  
    float* pFloatAccumulator
) 

//The GPU device function calculates the energy of the entity described by genotype, dockpars and the liganddata
//arrays in constant memory and returns it in the energy parameter. The parameter run_id has to be equal to the ID
//of the run whose population includes the current entity (which can be determined with blockIdx.x), since this
//determines which reference orientation should be used.
{
	energy = 0.0f;
#if defined (DEBUG_ENERGY_KERNEL)    
    float interE = 0.0f;
    float intraE = 0.0f;
#endif

	// Initializing gradients (forces) 
	// Derived from autodockdev/maps.py
	for (uint atom_id = hipThreadIdx_x;
		  atom_id < cData.dockpars.num_of_atoms;
		  atom_id+= hipBlockDim_x) {
		// Initialize coordinates
        calc_coords[atom_id].x = cData.pKerconst_conform->ref_coords_const[3*atom_id];
        calc_coords[atom_id].y = cData.pKerconst_conform->ref_coords_const[3*atom_id+1];
        calc_coords[atom_id].z = cData.pKerconst_conform->ref_coords_const[3*atom_id+2];
	}

	// General rotation moving vector
	float4 genrot_movingvec;
	genrot_movingvec.x = pGenotype[0];
	genrot_movingvec.y = pGenotype[1];
	genrot_movingvec.z = pGenotype[2];
	genrot_movingvec.w = 0.0f;
	// Convert orientation genes from sex. to radians
	float phi         = pGenotype[3] * DEG_TO_RAD;
	float theta       = pGenotype[4] * DEG_TO_RAD;
	float genrotangle = pGenotype[5] * DEG_TO_RAD;

	float4 genrot_unitvec;
	float sin_angle = sin(theta);
	float s2 = sin(genrotangle * 0.5f);
	genrot_unitvec.x = s2*sin_angle*cos(phi);
	genrot_unitvec.y = s2*sin_angle*sin(phi);
	genrot_unitvec.z = s2*cos(theta);
	genrot_unitvec.w = cos(genrotangle*0.5f);

	uint g1 = cData.dockpars.gridsize_x;
	uint g2 = cData.dockpars.gridsize_x_times_y;
	uint g3 = cData.dockpars.gridsize_x_times_y_times_z;

    __threadfence();
    __syncthreads();

	// ================================================
	// CALCULATING ATOMIC POSITIONS AFTER ROTATIONS
	// ================================================
	for (uint rotation_counter  = hipThreadIdx_x;
	          rotation_counter  < cData.dockpars.rotbondlist_length;
	          rotation_counter += hipBlockDim_x)
	{
		int rotation_list_element = cData.pKerconst_rotlist->rotlist_const[rotation_counter];

		if ((rotation_list_element & RLIST_DUMMY_MASK) == 0)	// If not dummy rotation
		{
			uint atom_id = rotation_list_element & RLIST_ATOMID_MASK;

			// Capturing atom coordinates
			float4 atom_to_rotate;
            atom_to_rotate.x = calc_coords[atom_id].x;
            atom_to_rotate.y = calc_coords[atom_id].y;
            atom_to_rotate.z = calc_coords[atom_id].z;
            atom_to_rotate.w = 0.0f;

			// initialize with general rotation values
			float4 rotation_unitvec = genrot_unitvec;
			float4 rotation_movingvec = genrot_movingvec;

			if ((rotation_list_element & RLIST_GENROT_MASK) == 0) // If rotating around rotatable bond
			{
				uint rotbond_id = (rotation_list_element & RLIST_RBONDID_MASK) >> RLIST_RBONDID_SHIFT;

				float rotation_angle = pGenotype[6+rotbond_id]*DEG_TO_RAD*0.5f;
				float s = sin(rotation_angle);
                rotation_unitvec.x = s*cData.pKerconst_conform->rotbonds_unit_vectors_const[3*rotbond_id];
                rotation_unitvec.y = s*cData.pKerconst_conform->rotbonds_unit_vectors_const[3*rotbond_id+1];
                rotation_unitvec.z = s*cData.pKerconst_conform->rotbonds_unit_vectors_const[3*rotbond_id+2];
                rotation_unitvec.w = cos(rotation_angle);
                rotation_movingvec.x = cData.pKerconst_conform->rotbonds_moving_vectors_const[3*rotbond_id];
                rotation_movingvec.y = cData.pKerconst_conform->rotbonds_moving_vectors_const[3*rotbond_id+1];
                rotation_movingvec.z = cData.pKerconst_conform->rotbonds_moving_vectors_const[3*rotbond_id+2];
                
				// Performing additionally the first movement which
				// is needed only if rotating around rotatable bond
				atom_to_rotate.x -= rotation_movingvec.x;
				atom_to_rotate.y -= rotation_movingvec.y;
				atom_to_rotate.z -= rotation_movingvec.z;
			}

			float4 quatrot_left = rotation_unitvec;
			// Performing rotation
			if ((rotation_list_element & RLIST_GENROT_MASK) != 0)	// If general rotation,
										// two rotations should be performed
										// (multiplying the quaternions)
			{
				// Calculating quatrot_left*ref_orientation_quats_const,
				// which means that reference orientation rotation is the first
				uint rid4 = 4 * run_id;
                float4 qt;
                qt.x = cData.pKerconst_conform->ref_orientation_quats_const[rid4+0];
                qt.y = cData.pKerconst_conform->ref_orientation_quats_const[rid4+1];
                qt.z = cData.pKerconst_conform->ref_orientation_quats_const[rid4+2];
                qt.w = cData.pKerconst_conform->ref_orientation_quats_const[rid4+3];
				quatrot_left = quaternion_multiply(quatrot_left, qt);
			}

			// Performing final movement and storing values
            float4 qt = quaternion_rotate(atom_to_rotate,quatrot_left);
			calc_coords[atom_id].x = qt.x + rotation_movingvec.x;
			calc_coords[atom_id].y = qt.y + rotation_movingvec.y;
			calc_coords[atom_id].z = qt.z + rotation_movingvec.z;
		} // End if-statement not dummy rotation

        __threadfence();
        __syncthreads();

	} // End rotation_counter for-loop

	// ================================================
	// CALCULATING INTERMOLECULAR ENERGY
	// ================================================
	for (uint atom_id = hipThreadIdx_x;
	          atom_id < cData.dockpars.num_of_atoms;
	          atom_id+= hipBlockDim_x)
	{
		uint atom_typeid = cData.pKerconst_interintra->atom_types_map_const[atom_id];
		float x = calc_coords[atom_id].x;
		float y = calc_coords[atom_id].y;
		float z = calc_coords[atom_id].z;
		float q = cData.pKerconst_interintra->atom_charges_const[atom_id];
		if ((x < 0) || (y < 0) || (z < 0) || (x >= cData.dockpars.gridsize_x-1)
				                  || (y >= cData.dockpars.gridsize_y-1)
						  || (z >= cData.dockpars.gridsize_z-1)){
			energy += 16777216.0f; //100000.0f;
			continue; // get on with loop as our work here is done (we crashed into the walls)
		}
		// Getting coordinates
		uint x_low  = (uint)floor(x); 
		uint y_low  = (uint)floor(y); 
		uint z_low  = (uint)floor(z);

		float dx = x - x_low;
		float omdx = 1.0 - dx;
		float dy = y - y_low; 
		float omdy = 1.0 - dy;
		float dz = z - z_low;
		float omdz = 1.0 - dz;

		// Calculating interpolation weights
		float weights[8];
		weights [idx_000] = omdx*omdy*omdz;
		weights [idx_100] = dx*omdy*omdz;
		weights [idx_010] = omdx*dy*omdz;
		weights [idx_110] = dx*dy*omdz;
		weights [idx_001] = omdx*omdy*dz;
		weights [idx_101] = dx*omdy*dz;
		weights [idx_011] = omdx*dy*dz;
		weights [idx_111] = dx*dy*dz;

		// Grid value at 000
		float* grid_value_000 = cData.pMem_fgrids + ((x_low  + y_low*g1  + z_low*g2)<<2);
		ulong mul_tmp = atom_typeid*g3<<2;
		// Calculating affinity energy
		energy += TRILININTERPOL((grid_value_000+mul_tmp), weights);

		#if defined (DEBUG_ENERGY_KERNEL)
		interE += TRILININTERPOL((grid_value_000+mul_tmp), weights);
		#endif

		// Capturing electrostatic values
		atom_typeid = cData.dockpars.num_of_map_atypes;

		mul_tmp = atom_typeid*g3<<2;
		// Calculating electrostatic energy
		energy += q * TRILININTERPOL((grid_value_000+mul_tmp), weights);

		#if defined (DEBUG_ENERGY_KERNEL)
		interE += q * TRILININTERPOL((grid_value_000+mul_tmp), weights);
		#endif

		// Capturing desolvation values
		atom_typeid = cData.dockpars.num_of_map_atypes+1;

		mul_tmp = atom_typeid*g3<<2;
		// Calculating desolvation energy
		energy += fabs(q) * TRILININTERPOL((grid_value_000+mul_tmp), weights);

		#if defined (DEBUG_ENERGY_KERNEL)
		interE += fabs(q) * TRILININTERPOL((grid_value_000+mul_tmp), weights);
		#endif
	} // End atom_id for-loop (INTERMOLECULAR ENERGY)

#if defined (DEBUG_ENERGY_KERNEL)
    REDUCEFLOATSUM(interE, pFloatAccumulator)
#endif

	// In paper: intermolecular and internal energy calculation
	// are independent from each other, -> NO BARRIER NEEDED
	// but require different operations,
	// thus, they can be executed only sequentially on the GPU.
	float delta_distance = 0.5f * cData.dockpars.smooth; 

	// ================================================
	// CALCULATING INTRAMOLECULAR ENERGY
	// ================================================
	for (uint contributor_counter = hipThreadIdx_x;
	          contributor_counter < cData.dockpars.num_of_intraE_contributors;
	          contributor_counter += hipBlockDim_x)

	{

		// Getting atom IDs
		uint atom1_id = cData.pKerconst_intracontrib->intraE_contributors_const[3*contributor_counter];
		uint atom2_id = cData.pKerconst_intracontrib->intraE_contributors_const[3*contributor_counter+1];
		bool hbond = (cData.pKerconst_intracontrib->intraE_contributors_const[3*contributor_counter+2] == 1);	// evaluates to 1 in case of H-bond, 0 otherwise

		// Calculating vector components of vector going
		// from first atom's to second atom's coordinates
		float subx = calc_coords[atom1_id].x - calc_coords[atom2_id].x;
		float suby = calc_coords[atom1_id].y - calc_coords[atom2_id].y;
		float subz = calc_coords[atom1_id].z - calc_coords[atom2_id].z;

		// Calculating atomic_distance
		float atomic_distance = sqrt(subx*subx + suby*suby + subz*subz)*cData.dockpars.grid_spacing;

		// Getting type IDs
		uint atom1_typeid = cData.pKerconst_interintra->atom_types_const[atom1_id];
		uint atom2_typeid = cData.pKerconst_interintra->atom_types_const[atom2_id];

		uint atom1_type_vdw_hb = cData.pKerconst_intra->atom1_types_reqm_const [atom1_typeid];
		uint atom2_type_vdw_hb = cData.pKerconst_intra->atom2_types_reqm_const [atom2_typeid];


		// Calculating energy contributions
		// Cuttoff1: internuclear-distance at 8A only for vdw and hbond.
		if (atomic_distance < 8.0f)
		{
			// Getting optimum pair distance (opt_distance) from reqm and reqm_hbond
			// reqm: equilibrium internuclear separation 
			//       (sum of the vdW radii of two like atoms (A)) in the case of vdW
			// reqm_hbond: equilibrium internuclear separation
			//  	 (sum of the vdW radii of two like atoms (A)) in the case of hbond 
			float opt_distance = (cData.pKerconst_intra->reqm_const [atom1_type_vdw_hb+ATYPE_NUM*(uint32_t)hbond] + cData.pKerconst_intra->reqm_const [atom2_type_vdw_hb+ATYPE_NUM*(uint32_t)hbond]);

			// Getting smoothed distance
			// smoothed_distance = function(atomic_distance, opt_distance)
			float smoothed_distance = opt_distance;

			if (atomic_distance <= (opt_distance - delta_distance)) {
				smoothed_distance = atomic_distance + delta_distance;
			}
			if (atomic_distance >= (opt_distance + delta_distance)) {
				smoothed_distance = atomic_distance - delta_distance;
			}

			// Calculating van der Waals / hydrogen bond term
			uint idx = atom1_typeid * cData.dockpars.num_of_atypes + atom2_typeid;
            float s2 = smoothed_distance * smoothed_distance;
            float s4 = s2 * s2;
            float s6 = s2 * s4;
            float s12 = s6 * s6;
            float s10 = s6 * (hbond ? s4 : 1.0f);
			energy +=   (cData.pKerconst_intra->VWpars_AC_const[idx] / s12) -
                        (cData.pKerconst_intra->VWpars_BD_const[idx] / s10);

			#if defined (DEBUG_ENERGY_KERNEL)
			intraE +=   (cData.pKerconst_intra->VWpars_AC_const[idx] / s12) -
                        (cData.pKerconst_intra->VWpars_BD_const[idx] / s10);
			#endif
		} // if cuttoff1 - internuclear-distance at 8A

		// Calculating energy contributions
		// Cutoff2: internuclear-distance at 20.48A only for el and sol.
		if (atomic_distance < 20.48f)
		{
			float q1 = cData.pKerconst_interintra->atom_charges_const[atom1_id];
			float q2 = cData.pKerconst_interintra->atom_charges_const[atom2_id];
			float dist2 = atomic_distance*atomic_distance;
			// Calculating desolvation term
			float desolv_energy =  ((cData.pKerconst_intra->dspars_S_const[atom1_typeid] +
						 cData.dockpars.qasp*fabs(q1)) * cData.pKerconst_intra->dspars_V_const[atom2_typeid] +
						(cData.pKerconst_intra->dspars_S_const[atom2_typeid] +
						 cData.dockpars.qasp*fabs(q2)) * cData.pKerconst_intra->dspars_V_const[atom1_typeid]) *
						(cData.dockpars.coeff_desolv*(12.96f-0.1063f*dist2*(1.0f-0.001947f*dist2)) / 
                        (12.96f+dist2*(0.4137f+dist2*(0.00357f+0.000112f*dist2))) // *native_exp(-0.03858025f*atomic_distance*atomic_distance);
							      );
			// Calculating electrostatic term
			float dist_shift=atomic_distance+1.261f;
			dist2=dist_shift*dist_shift;
			float diel = (1.105f / dist2)+0.0104f;
			float es_energy = cData.dockpars.coeff_elec * q1 * q2 / atomic_distance;
			energy += diel * es_energy + desolv_energy;

			#if defined (DEBUG_ENERGY_KERNEL)
			intraE += (cData.dockpars.coeff_elec * q1 * q2) /
                      (atomic_distance * (DIEL_A + (DIEL_B / (1.0f + DIEL_K*native_exp(-DIEL_B_TIMES_H*atomic_distance))))) +
						((cData.pKerconst_intra->dspars_S_const[atom1_typeid] +
						  cData.dockpars.qasp*fabs(q1)) * cData.pKerconst_intra->dspars_V_const[atom2_typeid] +
						 (cData.pKerconst_intra->dspars_S_const[atom2_typeid] +
						  cData.dockpars.qasp*fabs(q2))*cData.pKerconst_intra->dspars_V_const[atom1_typeid]) *
							cData.dockpars.coeff_desolv*exp(-0.03858025f*pow(atomic_distance, 2));
			#endif
		} // if cuttoff2 - internuclear-distance at 20.48A

		// ------------------------------------------------
		// Required only for flexrings
		// Checking if this is a CG-G0 atomic pair.
		// If so, then adding energy term (E = G * distance).
		// Initial specification required NON-SMOOTHED distance.
		// This interaction is evaluated at any distance,
		// so no cuttoffs considered here!
		if (((atom1_type_vdw_hb == ATYPE_CG_IDX) && (atom2_type_vdw_hb == ATYPE_G0_IDX)) || 
		    ((atom1_type_vdw_hb == ATYPE_G0_IDX) && (atom2_type_vdw_hb == ATYPE_CG_IDX))) 
        {
			energy += G * atomic_distance;
		}
		// ------------------------------------------------

	} // End contributor_counter for-loop (INTRAMOLECULAR ENERGY)


	// reduction to calculate energy
    REDUCEFLOATSUM(energy, pFloatAccumulator)
#if defined (DEBUG_ENERGY_KERNEL)
    REDUCEFLOATSUM(intraE, pFloatAccumulator)
#endif
}



// ============================================================================
// SECTION: Merge Energy and Gradient Calculations
// (Part of unified kernel file - continuous code, not a separate file)
// Combines force calculations and gradient computations for optimization
// ============================================================================

// IMPORTANT: The following block contains definitions
// already made either in energy or gradient calculation files.
// For that reason, these are commented here.

// IMPORTANT: the code of gradient calculation was the initial template.
// Then, statements corresponding to enery calculations were added gradually.
// The latter can be distinguised this way: they are place within lines without indentation.

#define CONVERT_INTO_ANGSTROM_RADIAN
#define SCFACTOR_ANGSTROM_RADIAN ((0.375 * 0.375)/(DEG_TO_RAD * DEG_TO_RAD))

// Enable restoring map gradient
// Currently, this is not a good idea
// #define RESTORING_MAP_GRADIENT

__device__ void gpu_calc_energrad(
			float* genotype,
			float& global_energy,
			int&   run_id,

            float3* calc_coords,
#if defined (DEBUG_ENERGY_KERNEL)
			float& interE,
			float& pintraE,
#endif

		    // Gradient-related arguments
		    // Calculate gradients (forces) for intermolecular energy
		    // Derived from autodockdev/maps.py
		    // "is_enabled_gradient_calc": enables gradient calculation.
		    // In Genetic-Generation: no need for gradients
		    // In Gradient-Minimizer: must calculate gradients
			float3* gradient,
			float* gradient_genotype,
            float* pFloatAccumulator
)
{
	float energy = 0.0f;
#if defined (DEBUG_ENERGY_KERNEL)
	interE = 0.0f;
	intraE = 0.0f;
#endif

	// Initializing gradients (forces) 
	// Derived from autodockdev/maps.py
	for (uint32_t atom_id = hipThreadIdx_x;
		  atom_id < cData.dockpars.num_of_atoms; // makes sure that gradient sum reductions give correct results if dockpars_num_atoms < NUM_OF_THREADS_PER_BLOCK
		  atom_id+= hipBlockDim_x) {
		// Initialize coordinates
		calc_coords[atom_id].x = cData.pKerconst_conform->ref_coords_const[3*atom_id];
        calc_coords[atom_id].y = cData.pKerconst_conform->ref_coords_const[3*atom_id+1];
        calc_coords[atom_id].z = cData.pKerconst_conform->ref_coords_const[3*atom_id+2];

		// Intermolecular gradients
		gradient[atom_id].x = (float)0;
		gradient[atom_id].y = (float)0;
		gradient[atom_id].z = (float)0;
	}

	// Initializing gradient genotypes
	for (int gene_cnt = hipThreadIdx_x;
		  gene_cnt < cData.dockpars.num_of_genes;
		  gene_cnt+= hipBlockDim_x) {
		gradient_genotype[gene_cnt] = 0.0f;
	}

	// General rotation moving vector
	float4 genrot_movingvec;
	genrot_movingvec.x = genotype[0];
	genrot_movingvec.y = genotype[1];
	genrot_movingvec.z = genotype[2];
	genrot_movingvec.w = 0.0;

	// Convert orientation genes from sex. to radians
	float phi         = genotype[3] * DEG_TO_RAD;
	float theta       = genotype[4] * DEG_TO_RAD;
	float genrotangle = genotype[5] * DEG_TO_RAD;

	float4 genrot_unitvec;
	float sin_angle = sin(theta);
	float s2 = sin(genrotangle*0.5f);
	genrot_unitvec.x = s2*sin_angle*cos(phi);
	genrot_unitvec.y = s2*sin_angle*sin(phi);
	genrot_unitvec.z = s2*cos(theta);
	genrot_unitvec.w = cos(genrotangle*0.5f);
	float is_theta_gt_pi = 1.0-2.0*(float)(sin_angle < 0.0f);

	uint32_t  g1 = cData.dockpars.gridsize_x;
	uint32_t  g2 = cData.dockpars.gridsize_x_times_y;
	uint32_t  g3 = cData.dockpars.gridsize_x_times_y_times_z;

    __threadfence();
    __syncthreads();

	// ================================================
	// CALCULATING ATOMIC POSITIONS AFTER ROTATIONS
	// ================================================
	for (uint32_t rotation_counter = hipThreadIdx_x;
	              rotation_counter < cData.dockpars.rotbondlist_length;
	              rotation_counter+=hipBlockDim_x)
	{
		int rotation_list_element = cData.pKerconst_rotlist->rotlist_const[rotation_counter];

		if ((rotation_list_element & RLIST_DUMMY_MASK) == 0)	// If not dummy rotation
		{
			uint32_t atom_id = rotation_list_element & RLIST_ATOMID_MASK;

			// Capturing atom coordinates
			float4 atom_to_rotate;
			atom_to_rotate.x = calc_coords[atom_id].x;
			atom_to_rotate.y = calc_coords[atom_id].y;
			atom_to_rotate.z = calc_coords[atom_id].z;
			atom_to_rotate.w = 0.0f;

			// initialize with general rotation values
			float4 rotation_unitvec = genrot_unitvec;
			float4 rotation_movingvec = genrot_movingvec;

			if ((rotation_list_element & RLIST_GENROT_MASK) == 0) // If rotating around rotatable bond
			{
				uint32_t rotbond_id = (rotation_list_element & RLIST_RBONDID_MASK) >> RLIST_RBONDID_SHIFT;

				float rotation_angle = genotype[6+rotbond_id]*DEG_TO_RAD*0.5f;
				float s = sin(rotation_angle);
				rotation_unitvec.x = s*cData.pKerconst_conform->rotbonds_unit_vectors_const[3*rotbond_id];
				rotation_unitvec.y = s*cData.pKerconst_conform->rotbonds_unit_vectors_const[3*rotbond_id+1];
				rotation_unitvec.z = s*cData.pKerconst_conform->rotbonds_unit_vectors_const[3*rotbond_id+2];
				rotation_unitvec.w = cos(rotation_angle);
				rotation_movingvec.x = cData.pKerconst_conform->rotbonds_moving_vectors_const[3*rotbond_id];
				rotation_movingvec.y = cData.pKerconst_conform->rotbonds_moving_vectors_const[3*rotbond_id+1];
				rotation_movingvec.z = cData.pKerconst_conform->rotbonds_moving_vectors_const[3*rotbond_id+2];

				// Performing additionally the first movement which
				// is needed only if rotating around rotatable bond
				atom_to_rotate.x -= rotation_movingvec.x;
				atom_to_rotate.y -= rotation_movingvec.y;
				atom_to_rotate.z -= rotation_movingvec.z;
			}

			float4 quatrot_left = rotation_unitvec;
			// Performing rotation
			if ((rotation_list_element & RLIST_GENROT_MASK) != 0)	// If general rotation,
										// two rotations should be performed
										// (multiplying the quaternions)
			{
				// Calculating quatrot_left*ref_orientation_quats_const,
				// which means that reference orientation rotation is the first
				uint32_t rid4 = 4 * run_id;
				float4 qt;
				qt.x = cData.pKerconst_conform->ref_orientation_quats_const[rid4+0];
				qt.y = cData.pKerconst_conform->ref_orientation_quats_const[rid4+1];
				qt.z = cData.pKerconst_conform->ref_orientation_quats_const[rid4+2];
				qt.w = cData.pKerconst_conform->ref_orientation_quats_const[rid4+3];
				quatrot_left = quaternion_multiply(quatrot_left, qt);
			}

			// Performing final movement and storing values
			float4 qt = quaternion_rotate(atom_to_rotate,quatrot_left);
			calc_coords[atom_id].x = qt.x + rotation_movingvec.x;
			calc_coords[atom_id].y = qt.y + rotation_movingvec.y;
			calc_coords[atom_id].z = qt.z + rotation_movingvec.z;            

		} // End if-statement not dummy rotation
        __threadfence();
        __syncthreads();


	} // End rotation_counter for-loop

	// ================================================
	// CALCULATING INTERMOLECULAR GRADIENTS
	// ================================================
	float weights[8];
	float cube[8];
	for (uint32_t atom_id = hipThreadIdx_x;
	              atom_id < cData.dockpars.num_of_atoms;
	              atom_id+= hipBlockDim_x)
	{
		float x = calc_coords[atom_id].x;
		float y = calc_coords[atom_id].y;
		float z = calc_coords[atom_id].z;
		float q = cData.pKerconst_interintra->atom_charges_const[atom_id];
		uint32_t atom_typeid = cData.pKerconst_interintra->atom_types_map_const[atom_id];

		if ((x < 0) || (y < 0) || (z < 0) || (x >= cData.dockpars.gridsize_x-1)
				                  || (y >= cData.dockpars.gridsize_y-1)
						  || (z >= cData.dockpars.gridsize_z-1)){
#ifdef RESTORING_MAP_GRADIENT
			x -= 0.5f * cData.dockpars.gridsize_x;
			y -= 0.5f * cData.dockpars.gridsize_y;
			z -= 0.5f * cData.dockpars.gridsize_z;
			energy += 21.0f * (x*x+y*y+z*z); //100000.0f;
			#if defined (DEBUG_ENERGY_KERNEL)
			interE += 21.0f * (x*x+y*y+z*z);
			#endif
			// Setting gradients (forces) penalties.
			// The idea here is to push the offending
			// molecule towards the center rather
			gradient[atom_id].x += (42.0f * x) / cData.dockpars.grid_spacing;
			gradient[atom_id].y += (42.0f * y) / cData.dockpars.grid_spacing;
			gradient[atom_id].z += (42.0f * z) / cData.dockpars.grid_spacing;
#else
			energy += 16777216.0f; //100000.0f;
			#if defined (DEBUG_ENERGY_KERNEL)
			interE += 16777216.0f; //100000.0f;
			#endif
			gradient[atom_id].x += 16777216.0f;
			gradient[atom_id].y += 16777216.0f;
			gradient[atom_id].z += 16777216.0f;
#endif
			continue;
		}
		// Getting coordinates
		float x_low  = floor(x);
		float y_low  = floor(y);
		float z_low  = floor(z);

		// Grid value at 000
		float* grid_value_000 = cData.pMem_fgrids + ((ulong)(x_low  + y_low*g1  + z_low*g2)<<2);

		float dx = x - x_low;
		float omdx = 1.0f - dx;
		float dy = y - y_low; 
		float omdy = 1.0f - dy;
		float dz = z - z_low;
		float omdz = 1.0f - dz;

		// Calculating interpolation weights
		weights [idx_000] = omdx*omdy*omdz;
		weights [idx_010] = omdx*dy*omdz;
		weights [idx_001] = omdx*omdy*dz;
		weights [idx_011] = omdx*dy*dz;
		weights [idx_100] = dx*omdy*omdz;
		weights [idx_110] = dx*dy*omdz;
		weights [idx_101] = dx*omdy*dz;
		weights [idx_111] = dx*dy*dz;

		ulong mul_tmp = atom_typeid*g3<<2;
		cube[0] = *(grid_value_000+mul_tmp+0);
		cube[1] = *(grid_value_000+mul_tmp+1);
		cube[2] = *(grid_value_000+mul_tmp+2);
		cube[3] = *(grid_value_000+mul_tmp+3);
		cube[4] = *(grid_value_000+mul_tmp+4);
		cube[5] = *(grid_value_000+mul_tmp+5);
		cube[6] = *(grid_value_000+mul_tmp+6);
		cube[7] = *(grid_value_000+mul_tmp+7);
		// Calculating affinity energy
		energy += cube[0]*weights[0] + cube[1]*weights[1] + cube[2]*weights[2] + cube[3]*weights[3] + cube[4]*weights[4] + cube[5]*weights[5] + cube[6]*weights[6] + cube[7]*weights[7];
		#if defined (DEBUG_ENERGY_KERNEL)
		interE += cube[0]*weights[0] + cube[1]*weights[1] + cube[2]*weights[2] + cube[3]*weights[3] + cube[4]*weights[4] + cube[5]*weights[5] + cube[6]*weights[6] + cube[7]*weights[7];
		#endif
		// -------------------------------------------------------------------
		// Deltas dx, dy, dz are already normalized 
		// (by host/src/getparameters.cpp) in AutoDock-GPU.
		// The correspondance between vertices in xyz axes is:
		// 0, 1, 2, 3, 4, 5, 6, 7  and  000, 100, 010, 001, 101, 110, 011, 111
		// -------------------------------------------------------------------
		/*
		    deltas: (x-x0)/(x1-x0), (y-y0...
		    vertices: (000, 100, 010, 001, 101, 110, 011, 111)        

			  Z
			  '
			  3 - - - - 6
			 /.        /|
			4 - - - - 7 |
			| '       | |
			| 0 - - - + 2 -- Y
			'/        |/
			1 - - - - 5
		       /
		      X
		*/

		// -------------------------------------------------------------------
		// Calculating gradients (forces) corresponding to 
		// "atype" intermolecular energy
		// Derived from autodockdev/maps.py
		// -------------------------------------------------------------------

		// Vector in x-direction
/*		x10 = cube [idx_100] - cube [idx_000]; // z = 0
		x52 = cube [idx_110] - cube [idx_010]; // z = 0
		x43 = cube [idx_101] - cube [idx_001]; // z = 1
		x76 = cube [idx_111] - cube [idx_011]; // z = 1
		vx_z0 = omdy * x10 + dy * x52;     // z = 0
		vx_z1 = omdy * x43 + dy * x76;     // z = 1
		gradient_inter_x[atom_id] += omdz * vx_z0 + dz * vx_z1;

		// AT - reduced to two variables:
		vx_z0 = omdy * (cube [idx_100] - cube [idx_000]) + dy * (cube [idx_110] - cube [idx_010]);     // z = 0
		vx_z1 = omdy * (cube [idx_101] - cube [idx_001]) + dy * (cube [idx_111] - cube [idx_011]);     // z = 1 */

		// AT - all in one go with no intermediate variables (following calcs are similar)
		// Vector in x-direction
		gradient[atom_id].x += (omdz * (omdy * (cube [idx_100] - cube [idx_000]) + dy * (cube [idx_110] - cube [idx_010])) +
		                               dz * (omdy * (cube [idx_101] - cube [idx_001]) + dy * (cube [idx_111] - cube [idx_011]))) / cData.dockpars.grid_spacing;
		// Vector in y-direction
		gradient[atom_id].y += (omdz * (omdx * (cube [idx_010] - cube [idx_000]) + dx * (cube [idx_110] - cube [idx_100])) +
		                               dz * (omdx * (cube [idx_011] - cube [idx_001]) + dx * (cube [idx_111] - cube [idx_101]))) / cData.dockpars.grid_spacing;
		// Vectors in z-direction
		gradient[atom_id].z += (omdy * (omdx * (cube [idx_001] - cube [idx_000]) + dx * (cube [idx_101] - cube [idx_100])) +
		                               dy * (omdx * (cube [idx_011] - cube [idx_010]) + dx * (cube [idx_111] - cube [idx_110]))) / cData.dockpars.grid_spacing;
		// -------------------------------------------------------------------
		// Calculating gradients (forces) corresponding to 
		// "elec" intermolecular energy
		// Derived from autodockdev/maps.py
		// -------------------------------------------------------------------

		// Capturing electrostatic values
		atom_typeid = cData.dockpars.num_of_map_atypes;

		mul_tmp = atom_typeid*g3<<2; // different atom type id to get charge IA
		cube[0] = *(grid_value_000+mul_tmp+0);
		cube[1] = *(grid_value_000+mul_tmp+1);
		cube[2] = *(grid_value_000+mul_tmp+2);
		cube[3] = *(grid_value_000+mul_tmp+3);
		cube[4] = *(grid_value_000+mul_tmp+4);
		cube[5] = *(grid_value_000+mul_tmp+5);
		cube[6] = *(grid_value_000+mul_tmp+6);
		cube[7] = *(grid_value_000+mul_tmp+7);

		// Calculating affinity energy
		energy += q * (cube[0]*weights[0] + cube[1]*weights[1] + cube[2]*weights[2] + cube[3]*weights[3] + cube[4]*weights[4] + cube[5]*weights[5] + cube[6]*weights[6] + cube[7]*weights[7]);
		#if defined (DEBUG_ENERGY_KERNEL)
		interE += q *(cube[0]*weights[0] + cube[1]*weights[1] + cube[2]*weights[2] + cube[3]*weights[3] + cube[4]*weights[4] + cube[5]*weights[5] + cube[6]*weights[6] + cube[7]*weights[7]);
		#endif
        
        float q1 = q / cData.dockpars.grid_spacing;

		// Vector in x-direction
		gradient[atom_id].x += q1 * ( omdz * (omdy * (cube [idx_100] - cube [idx_000]) + dy * (cube [idx_110] - cube [idx_010])) +
		                                     dz * (omdy * (cube [idx_101] - cube [idx_001]) + dy * (cube [idx_111] - cube [idx_011])));
		// Vector in y-direction
		gradient[atom_id].y += q1 * ( omdz * (omdx * (cube [idx_010] - cube [idx_000]) + dx * (cube [idx_110] - cube [idx_100])) +
		                                     dz * (omdx * (cube [idx_011] - cube [idx_001]) + dx * (cube [idx_111] - cube [idx_101])));
		// Vectors in z-direction
		gradient[atom_id].z += q1 * ( omdy * (omdx * (cube [idx_001] - cube [idx_000]) + dx * (cube [idx_101] - cube [idx_100])) +
		                                     dy * (omdx * (cube [idx_011] - cube [idx_010]) + dx * (cube [idx_111] - cube [idx_110])));
		// -------------------------------------------------------------------
		// Calculating gradients (forces) corresponding to 
		// "dsol" intermolecular energy
		// Derived from autodockdev/maps.py
		// -------------------------------------------------------------------
		// Need only magnitude of charge from here on down
		q = fabs(q);
		// Capturing desolvation values (atom_typeid+1 compared to above => mul_tmp + g3*4)
		mul_tmp += g3<<2;
		cube[0] = *(grid_value_000+mul_tmp+0);
		cube[1] = *(grid_value_000+mul_tmp+1);
		cube[2] = *(grid_value_000+mul_tmp+2);
		cube[3] = *(grid_value_000+mul_tmp+3);
		cube[4] = *(grid_value_000+mul_tmp+4);
		cube[5] = *(grid_value_000+mul_tmp+5);
		cube[6] = *(grid_value_000+mul_tmp+6);
		cube[7] = *(grid_value_000+mul_tmp+7);

		// Calculating affinity energy
		energy += q * (cube[0]*weights[0] + cube[1]*weights[1] + cube[2]*weights[2] + cube[3]*weights[3] + cube[4]*weights[4] + cube[5]*weights[5] + cube[6]*weights[6] + cube[7]*weights[7]);
		#if defined (DEBUG_ENERGY_KERNEL)
		interE += q *(cube[0]*weights[0] + cube[1]*weights[1] + cube[2]*weights[2] + cube[3]*weights[3] + cube[4]*weights[4] + cube[5]*weights[5] + cube[6]*weights[6] + cube[7]*weights[7]);
		#endif
        
        q1 = fabs(q1);
		// Vector in x-direction
		gradient[atom_id].x += q1 * ( omdz * (omdy * (cube [idx_100] - cube [idx_000]) + dy * (cube [idx_110] - cube [idx_010])) +
		                                     dz * (omdy * (cube [idx_101] - cube [idx_001]) + dy * (cube [idx_111] - cube [idx_011])));
		// Vector in y-direction
		gradient[atom_id].y += q1 * ( omdz * (omdx * (cube [idx_010] - cube [idx_000]) + dx * (cube [idx_110] - cube [idx_100])) +
		                                     dz * (omdx * (cube [idx_011] - cube [idx_001]) + dx * (cube [idx_111] - cube [idx_101])));
		// Vectors in z-direction
		gradient[atom_id].z += q1 * ( omdy * (omdx * (cube [idx_001] - cube [idx_000]) + dx * (cube [idx_101] - cube [idx_100])) +
		                                     dy * (omdx * (cube [idx_011] - cube [idx_010]) + dx * (cube [idx_111] - cube [idx_110])));
		// -------------------------------------------------------------------
	} // End atom_id for-loop (INTERMOLECULAR ENERGY)
    __threadfence();
    __syncthreads();

	// Inter- and intra-molecular energy calculation
	// are independent from each other, so NO barrier is needed here.
	// As these two require different operations,
	// they can be executed only sequentially on the GPU.
	float delta_distance = 0.5f * cData.dockpars.smooth;
	float smoothed_distance;

	// ================================================
	// CALCULATING INTRAMOLECULAR GRADIENTS
	// ================================================
#ifdef REPRO
        // Simplest way to ensure random order of atomic addition doesn't make answers irreproducible: use only 1 thread
        if (hipThreadIdx_x==0) for (uint32_t contributor_counter = 0; contributor_counter < cData.dockpars.num_of_intraE_contributors; contributor_counter+= 1) {
#else 
	for (uint32_t contributor_counter = hipThreadIdx_x;
	              contributor_counter < cData.dockpars.num_of_intraE_contributors;
	              contributor_counter+= hipBlockDim_x) {
#endif
		// Storing in a private variable 
		// the gradient contribution of each contributing atomic pair
		float priv_gradient_per_intracontributor= 0.0f;

		// Getting atom IDs
		uint32_t atom1_id = cData.pKerconst_intracontrib->intraE_contributors_const[3*contributor_counter];
		uint32_t atom2_id = cData.pKerconst_intracontrib->intraE_contributors_const[3*contributor_counter+1];
        bool hbond = (cData.pKerconst_intracontrib->intraE_contributors_const[3*contributor_counter+2] == 1);	// evaluates to 1 in case of H-bond, 0 otherwise

		// Calculating vector components of vector going
		// from first atom's to second atom's coordinates
		float subx = calc_coords[atom1_id].x - calc_coords[atom2_id].x;
		float suby = calc_coords[atom1_id].y - calc_coords[atom2_id].y;
		float subz = calc_coords[atom1_id].z - calc_coords[atom2_id].z;

		// Calculating atomic_distance
		float dist = sqrt(subx*subx + suby*suby + subz*subz);
		float atomic_distance = dist * cData.dockpars.grid_spacing;

		// Getting type IDs
		uint32_t atom1_typeid = cData.pKerconst_interintra->atom_types_const[atom1_id];
		uint32_t atom2_typeid = cData.pKerconst_interintra->atom_types_const[atom2_id];

		uint32_t atom1_type_vdw_hb = cData.pKerconst_intra->atom1_types_reqm_const [atom1_typeid];
		uint32_t atom2_type_vdw_hb = cData.pKerconst_intra->atom2_types_reqm_const [atom2_typeid];

		// ------------------------------------------------
		// Required only for flexrings
		// Checking if this is a CG-G0 atomic pair.
		// If so, then adding energy term (E = G * distance).
		// Initial specification required NON-SMOOTHED distance.
		// This interaction is evaluated at any distance,
		// so no cuttoffs considered here!
		// vbond is G when calculating flexrings, 0.0 otherwise
		float vbond = G * (float)(((atom1_type_vdw_hb == ATYPE_CG_IDX) && (atom2_type_vdw_hb == ATYPE_G0_IDX)) ||
					  ((atom1_type_vdw_hb == ATYPE_G0_IDX) && (atom2_type_vdw_hb == ATYPE_CG_IDX)));
		energy += vbond * atomic_distance;
		priv_gradient_per_intracontributor += vbond;
		// ------------------------------------------------

		// Calculating energy contributions
		// Cuttoff1: internuclear-distance at 8A only for vdw and hbond.
		if (atomic_distance < 8.0f)
		{
			// Getting optimum pair distance (opt_distance) from reqm and reqm_hbond
			// reqm: equilibrium internuclear separation 
			//       (sum of the vdW radii of two like atoms (A)) in the case of vdW
			// reqm_hbond: equilibrium internuclear separation
			//  	 (sum of the vdW radii of two like atoms (A)) in the case of hbond 
			float opt_distance = (cData.pKerconst_intra->reqm_const [atom1_type_vdw_hb+ATYPE_NUM*(uint32_t)hbond] + cData.pKerconst_intra->reqm_const [atom2_type_vdw_hb+ATYPE_NUM*(uint32_t)hbond]);

			// Getting smoothed distance
			// smoothed_distance = function(atomic_distance, opt_distance)
			float opt_dist_delta = opt_distance - atomic_distance;
			if(fabs(opt_dist_delta)>=delta_distance){
				smoothed_distance = atomic_distance + copysign(delta_distance,opt_dist_delta);
			} else smoothed_distance = opt_distance;
			// Calculating van der Waals / hydrogen bond term
			uint32_t idx = atom1_typeid * cData.dockpars.num_of_atypes + atom2_typeid;
			float nvbond = 1.0 - vbond;
            float s2 = smoothed_distance * smoothed_distance;
            float s4 = s2 * s2;
            float s6 = s2 * s4;
            float s12 = s6 * s6;
            float s10 = s6 * (hbond ? s4 : 1.0f);
			float A = nvbond * cData.pKerconst_intra->VWpars_AC_const[idx] / s12;
			float B = nvbond * cData.pKerconst_intra->VWpars_BD_const[idx] / s10;
			energy += A - B;
			priv_gradient_per_intracontributor += ((6.0f+4.0f*(uint32_t)hbond) * B - 12.0f * A) / smoothed_distance;
			#if defined (DEBUG_ENERGY_KERNEL)
			intraE += A - B;
			#endif
		} // if cuttoff1 - internuclear-distance at 8A

		// Calculating energy contributions
		// Cuttoff2: internuclear-distance at 20.48A only for el and sol.
		if (atomic_distance < 20.48f)
		{
			float q1 = cData.pKerconst_interintra->atom_charges_const[atom1_id];
			float q2 = cData.pKerconst_interintra->atom_charges_const[atom2_id];
//			float exp_el = native_exp(DIEL_B_TIMES_H*atomic_distance);
			float dist2 = atomic_distance*atomic_distance;
			// Calculating desolvation term
			// 1/25.92 = 0.038580246913580245
			float desolv_energy =  ((cData.pKerconst_intra->dspars_S_const[atom1_typeid] +
						 cData.dockpars.qasp*fabs(q1)) * cData.pKerconst_intra->dspars_V_const[atom2_typeid] +
						(cData.pKerconst_intra->dspars_S_const[atom2_typeid] +
						 cData.dockpars.qasp*fabs(q2)) * cData.pKerconst_intra->dspars_V_const[atom1_typeid]) *
                               (
								cData.dockpars.coeff_desolv*(12.96f-0.1063f*dist2*(1.0f-0.001947f*dist2)) /
								(12.96f+dist2*(0.4137f+dist2*(0.00357f+0.000112f*dist2)))
							      );

            // Calculating electrostatic term
			float dist_shift=atomic_distance+1.588f;
			dist2=dist_shift*dist_shift;
			float disth_shift=atomic_distance+0.794f;
			float disth4=disth_shift*disth_shift;
			disth4*=disth4;
			float diel = 1.404f / dist2 + 0.072f / disth4 + 0.00831f;
			float es_energy = cData.dockpars.coeff_elec * q1 * q2 / atomic_distance;
			energy += diel * es_energy + desolv_energy;

			#if defined (DEBUG_ENERGY_KERNEL)
            intraE += diel * es_energy + desolv_energy;
			#endif

			// http://www.wolframalpha.com/input/?i=1%2F(x*(A%2B(B%2F(1%2BK*exp(-h*B*x)))))
/*			float exp_el_DIEL_K = exp_el + DIEL_K;
			float upper = DIEL_A * exp_el_DIEL_K*exp_el_DIEL_K +
				      DIEL_B * exp_el * (DIEL_B_TIMES_H_TIMES_K*atomic_distance + exp_el_DIEL_K);
			float lower = atomic_distance * (DIEL_A * exp_el_DIEL_K + DIEL_B * exp_el);
			lower *= lower;*/

//			priv_gradient_per_intracontributor +=  -dockpars_coeff_elec * q1 * q2 * native_divide (upper, lower) -
//								0.0771605f * atomic_distance * desolv_energy;
			priv_gradient_per_intracontributor +=  -(es_energy / atomic_distance) * diel - es_energy * ((2.808f / (dist2*dist_shift)) + (0.288f / (disth4*disth_shift))) -
								0.0771605f * atomic_distance * desolv_energy; // 1/3.6^2 = 1/12.96 = 0.0771605
		} // if cuttoff2 - internuclear-distance at 20.48A


		// Decomposing "priv_gradient_per_intracontributor"
		// into the contribution of each atom of the pair.
		// Distances in Angstroms of vector that goes from
		// "atom1_id"-to-"atom2_id", therefore - subx, - suby, and - subz are used
		float grad_div_dist = -priv_gradient_per_intracontributor / dist;
		float priv_intra_gradient_x = subx * grad_div_dist;
		float priv_intra_gradient_y = suby * grad_div_dist;
		float priv_intra_gradient_z = subz * grad_div_dist;
		
		// Calculating gradients in xyz components.
		// Gradients for both atoms in a single contributor pair
		// have the same magnitude, but opposite directions
		ATOMICSUBF32(&gradient[atom1_id].x, priv_intra_gradient_x);
		ATOMICSUBF32(&gradient[atom1_id].y, priv_intra_gradient_y);
		ATOMICSUBF32(&gradient[atom1_id].z, priv_intra_gradient_z);

		ATOMICADDF32(&gradient[atom2_id].x, priv_intra_gradient_x);
		ATOMICADDF32(&gradient[atom2_id].y, priv_intra_gradient_y);
		ATOMICADDF32(&gradient[atom2_id].z, priv_intra_gradient_z);
	} // End contributor_counter for-loop (INTRAMOLECULAR ENERGY)
    __threadfence();
    __syncthreads();

    
	// Transform gradients_inter_{x|y|z} 
	// into local_gradients[i] (with four quaternion genes)
	// Derived from autodockdev/motions.py/forces_to_delta_genes()

	// Transform local_gradients[i] (with four quaternion genes)
	// into local_gradients[i] (with three Shoemake genes)
	// Derived from autodockdev/motions.py/_get_cube3_gradient()
	// ------------------------------------------

	// start by populating "gradient_intra_*" with torque values
    float4 torque_rot;
    torque_rot.x = 0.0f;
    torque_rot.y = 0.0f;
    torque_rot.z = 0.0f;
	for (uint32_t atom_cnt = hipThreadIdx_x;
		  atom_cnt < cData.dockpars.num_of_atoms;
		  atom_cnt+= hipBlockDim_x) {
		float3 r;
        r.x = (calc_coords[atom_cnt].x - genrot_movingvec.x) * cData.dockpars.grid_spacing;
        r.y = (calc_coords[atom_cnt].y - genrot_movingvec.y) * cData.dockpars.grid_spacing;
        r.z = (calc_coords[atom_cnt].z - genrot_movingvec.z) * cData.dockpars.grid_spacing;

		// Re-using "gradient_inter_*" for total gradient (inter+intra)
		float3 force;
		force.x = gradient[atom_cnt].x;
		force.y = gradient[atom_cnt].y; 
		force.z = gradient[atom_cnt].z;
		float4 tr = cross(r, force);
		torque_rot.x += tr.x;
        torque_rot.y += tr.y;
        torque_rot.z += tr.z;
	}

	// Do a reduction over the total gradient containing prepared "gradient_intra_*" values    
    REDUCEFLOATSUM(torque_rot.x, pFloatAccumulator);
    REDUCEFLOATSUM(torque_rot.y, pFloatAccumulator);
    REDUCEFLOATSUM(torque_rot.z, pFloatAccumulator);    
    
    

    // TODO
	// -------------------------------------------------------
	// Obtaining energy and translation-related gradients
	// -------------------------------------------------------
	// reduction over partial energies and prepared "gradient_intra_*" values
    REDUCEFLOATSUM(energy, pFloatAccumulator);
#if defined (DEBUG_ENERGY_KERNEL)
    REDUCEFLOATSUM(intraE, pFloatAccumulator);
#endif 
    float gx = 0.0f;
    float gy = 0.0f;
    float gz = 0.0f;
    for (uint32_t idx = hipThreadIdx_x; idx < cData.dockpars.num_of_atoms; idx += hipBlockDim_x)
    {
        gx += gradient[idx].x;
        gy += gradient[idx].y;
        gz += gradient[idx].z;
    }
    REDUCEFLOATSUM(gx, pFloatAccumulator);
    REDUCEFLOATSUM(gy, pFloatAccumulator);
    REDUCEFLOATSUM(gz, pFloatAccumulator);
    
    global_energy = energy;
	if (hipThreadIdx_x == 0) {

		// Scaling gradient for translational genes as
		// their corresponding gradients were calculated in the space
		// where these genes are in Angstrom,
		// but AutoDock-GPU translational genes are within in grids
		gradient_genotype[0] = gx * cData.dockpars.grid_spacing;
		gradient_genotype[1] = gy * cData.dockpars.grid_spacing;
		gradient_genotype[2] = gz * cData.dockpars.grid_spacing;

		#if defined (PRINT_GRAD_TRANSLATION_GENES)
		printf("\n%s\n", "----------------------------------------------------------");
		printf("gradient_x:%f\n", gradient_genotype [0]);
		printf("gradient_y:%f\n", gradient_genotype [1]);
		printf("gradient_z:%f\n", gradient_genotype [2]);
		#endif
	}
    __threadfence();
    __syncthreads();

	// ------------------------------------------
	// Obtaining rotation-related gradients
	// ------------------------------------------ 
				

	if (hipThreadIdx_x == 0) {
		#if defined (PRINT_GRAD_ROTATION_GENES)
		printf("\n%s\n", "----------------------------------------------------------");
		printf("%-20s %-10.6f %-10.6f %-10.6f\n", "final torque: ", torque_rot.x, torque_rot.y, torque_rot.z);
		#endif

		// Derived from rotation.py/axisangle_to_q()
		// genes[3:7] = rotation.axisangle_to_q(torque, rad)
		float torque_length = norm3df(torque_rot.x, torque_rot.y, torque_rot.z);
		torque_length += (torque_length<1e-20)*1e-20;
		
		#if defined (PRINT_GRAD_ROTATION_GENES)
		printf("\n%s\n", "----------------------------------------------------------");
		printf("%-20s %-10.6f\n", "torque length: ", torque_length);
		#endif

		/*
		// Infinitesimal rotation in radians
		const float infinitesimal_radian = 1E-5;
		*/

		// Finding the quaternion that performs
		// the infinitesimal rotation around torque axis
		float4 quat_torque;
        quat_torque.x = torque_rot.x * SIN_HALF_INFINITESIMAL_RADIAN / torque_length;
        quat_torque.y = torque_rot.y * SIN_HALF_INFINITESIMAL_RADIAN / torque_length;
        quat_torque.z = torque_rot.z * SIN_HALF_INFINITESIMAL_RADIAN / torque_length;
		quat_torque.w = COS_HALF_INFINITESIMAL_RADIAN;

		#if defined (PRINT_GRAD_ROTATION_GENES)
		printf("\n%s\n", "----------------------------------------------------------");
		printf("%-20s %-10.6f\n", "INFINITESIMAL_RADIAN: ", INFINITESIMAL_RADIAN);
		printf("%-20s %-10.6f %-10.6f %-10.6f %-10.6f\n", "quat_torque (w,x,y,z): ", quat_torque.w, quat_torque.x, quat_torque.y, quat_torque.z);
		#endif

		// Converting quaternion gradients into orientation gradients 
		// Derived from autodockdev/motion.py/_get_cube3_gradient
		#if defined (PRINT_GRAD_ROTATION_GENES)
		printf("\n%s\n", "----------------------------------------------------------");
		printf("%-30s %-10.6f %-10.6f %-10.6f %-10.6f\n", "current_q (w,x,y,z): ", genrot_unitvec.w, genrot_unitvec.x, genrot_unitvec.y, genrot_unitvec.z);
		#endif

		// This is where we want to be in quaternion space
		// target_q = rotation.q_mult(q, current_q)
		float4 target_q = quaternion_multiply(quat_torque, genrot_unitvec);

		#if defined (PRINT_GRAD_ROTATION_GENES)
		printf("\n%s\n", "----------------------------------------------------------");
		printf("%-30s %-10.6f %-10.6f %-10.6f %-10.6f\n", "target_q (w,x,y,z): ", target_q.w, target_q.x, target_q.y, target_q.z);
		#endif

		// This is where we are in the orientation axis-angle space
		// Equivalent to "current_oclacube" in autodockdev/motions.py
		float current_phi      = fmod_pi2(PI_TIMES_2 + phi);
		float current_theta    = fmod_pi2(PI_TIMES_2 + theta);
		float current_rotangle = fmod_pi2(PI_TIMES_2 + genrotangle);

		// This is where we want to be in the orientation axis-angle space
		float target_phi, target_theta, target_rotangle;

		// target_oclacube = quaternion_to_oclacube(target_q, theta_larger_than_pi)
		// Derived from autodockdev/motions.py/quaternion_to_oclacube()
		// In our terms means quaternion_to_oclacube(target_q{w|x|y|z}, theta_larger_than_pi)
		target_rotangle = 2.0f * fast_acos(target_q.w); // = 2.0f * ang;
		float sin_ang = sqrt(1.0f-target_q.w*target_q.w); // = native_sin(ang);

		target_theta = PI_TIMES_2 + is_theta_gt_pi * fast_acos(target_q.z / sin_ang );
		target_phi   = fmod_pi2((atan2( is_theta_gt_pi*target_q.y, is_theta_gt_pi*target_q.x) + PI_TIMES_2));

		#if defined (PRINT_GRAD_ROTATION_GENES)
		printf("\n%s\n", "----------------------------------------------------------");
		printf("%-30s %-10.6f %-10.6f %-10.6f\n", "target_axisangle (1,2,3): ", target_phi, target_theta, target_rotangle);
		#endif
		
		// The infinitesimal rotation will produce an infinitesimal displacement
		// in shoemake space. This is to guarantee that the direction of
		// the displacement in shoemake space is not distorted.
		// The correct amount of displacement in shoemake space is obtained
		// by multiplying the infinitesimal displacement by shoemake_scaling:
		//float shoemake_scaling = native_divide(torque_length, INFINITESIMAL_RADIAN/*infinitesimal_radian*/);
		float orientation_scaling = torque_length * INV_INFINITESIMAL_RADIAN;

		#if defined (PRINT_GRAD_ROTATION_GENES)
		printf("\n%s\n", "----------------------------------------------------------");
		printf("%-30s %-10.6f\n", "orientation_scaling: ", orientation_scaling);
		#endif

		// Derivates in cube3
		float grad_phi, grad_theta, grad_rotangle;
		grad_phi      = orientation_scaling * (fmod_pi2(target_phi      - current_phi      + PI_FLOAT) - PI_FLOAT);
		grad_theta    = orientation_scaling * (fmod_pi2(target_theta    - current_theta    + PI_FLOAT) - PI_FLOAT);
		grad_rotangle = orientation_scaling * (fmod_pi2(target_rotangle - current_rotangle + PI_FLOAT) - PI_FLOAT);

		#if defined (PRINT_GRAD_ROTATION_GENES)
		printf("\n%s\n", "----------------------------------------------------------");
		printf("%-30s \n", "grad_axisangle (1,2,3) - before empirical scaling: ");
		printf("%-13s %-13s %-13s \n", "grad_phi", "grad_theta", "grad_rotangle");
		printf("%-13.6f %-13.6f %-13.6f\n", grad_phi, grad_theta, grad_rotangle);
		#endif

		// Correcting theta gradients interpolating 
		// values from correction look-up-tables
		// (X0,Y0) and (X1,Y1) are known points
		// How to find the Y value in the straight line between Y0 and Y1,
		// corresponding to a certain X?
		/*
			| dependence_on_theta_const
			| dependence_on_rotangle_const
			|
			|
			|                        Y1
			|
			|             Y=?
			|    Y0   
			|_________________________________ angle_const
			     X0  	X	 X1
		*/

		// Finding the index-position of "grad_delta" in the "angle_const" array
		//uint index_theta    = floor(native_divide(current_theta    - angle_const[0], angle_delta));
		//uint index_rotangle = floor(native_divide(current_rotangle - angle_const[0], angle_delta));
		uint index_theta    = floor((current_theta    - cData.pMem_angle_const[0]) * inv_angle_delta);
		uint index_rotangle = floor((current_rotangle - cData.pMem_angle_const[0]) * inv_angle_delta);

		// Interpolating theta values
		// X0 -> index - 1
		// X1 -> index + 1
		// Expresed as weighted average:
		// Y = [Y0 * ((X1 - X) / (X1-X0))] +  [Y1 * ((X - X0) / (X1-X0))]
		// Simplified for GPU (less terms):
		// Y = [Y0 * (X1 - X) + Y1 * (X - X0)] / (X1 - X0)
		// Taking advantage of constant:
		// Y = [Y0 * (X1 - X) + Y1 * (X - X0)] * inv_angle_delta

		float X0, Y0;
		float X1, Y1;
		float dependence_on_theta;  	//Y = dependence_on_theta

		// Using interpolation on out-of-bounds elements results in hang
		if ((index_theta <= 0) || (index_theta >= 999))
		{
			dependence_on_theta = cData.pMem_dependence_on_theta_const[stick_to_bounds(index_theta,0,999)];
		} else
		{
			X0 = cData.pMem_angle_const[index_theta];
			X1 = cData.pMem_angle_const[index_theta+1];
			Y0 = cData.pMem_dependence_on_theta_const[index_theta];
			Y1 = cData.pMem_dependence_on_theta_const[index_theta+1];
			dependence_on_theta = (Y0 * (X1-current_theta) + Y1 * (current_theta-X0)) * inv_angle_delta;
		}
		
		#if defined (PRINT_GRAD_ROTATION_GENES)
		printf("\n%s\n", "----------------------------------------------------------");
		printf("%-30s %-10.6f\n", "dependence_on_theta: ", dependence_on_theta);
		#endif

		// Interpolating rotangle values
		float dependence_on_rotangle; 	//Y = dependence_on_rotangle
		// Using interpolation on previous and/or next elements results in hang
		// Using interpolation on out-of-bounds elements results in hang
		if ((index_rotangle <= 0) || (index_rotangle >= 999))
		{
			dependence_on_rotangle = cData.pMem_dependence_on_rotangle_const[stick_to_bounds(index_rotangle,0,999)];
		} else
		{
			X0 = cData.pMem_angle_const[index_rotangle];
			X1 = cData.pMem_angle_const[index_rotangle+1];
			Y0 = cData.pMem_dependence_on_rotangle_const[index_rotangle];
			Y1 = cData.pMem_dependence_on_rotangle_const[index_rotangle+1];
			dependence_on_rotangle = (Y0 * (X1-current_rotangle) + Y1 * (current_rotangle-X0)) * inv_angle_delta;
		}

		#if defined (PRINT_GRAD_ROTATION_GENES)
		printf("\n%s\n", "----------------------------------------------------------");
		printf("%-30s %-10.6f\n", "dependence_on_rotangle: ", dependence_on_rotangle);
		#endif

		// Setting gradient rotation-related genotypes in cube
		// Multiplicating by DEG_TO_RAD is to make it uniform to DEG (see torsion gradients)
		gradient_genotype[3] = (grad_phi / (dependence_on_theta * dependence_on_rotangle))  * DEG_TO_RAD;
		gradient_genotype[4] = (grad_theta / dependence_on_rotangle)			* DEG_TO_RAD; 
		gradient_genotype[5] = grad_rotangle                                                            * DEG_TO_RAD;
		#if defined (PRINT_GRAD_ROTATION_GENES)
		printf("\n%s\n", "----------------------------------------------------------");
		printf("%-30s \n", "grad_axisangle (1,2,3) - after empirical scaling: ");
		printf("%-13s %-13s %-13s \n", "grad_phi", "grad_theta", "grad_rotangle");
		printf("%-13.6f %-13.6f %-13.6f\n", gradient_genotype[3], gradient_genotype[4], gradient_genotype[5]);
		#endif
	}
    __threadfence();
    __syncthreads();

	// ------------------------------------------
	// Obtaining torsion-related gradients
	// ------------------------------------------
	uint32_t num_torsion_genes = cData.dockpars.num_of_genes-6;
#ifdef REPRO
	// Simplest way to ensure random order of atomic addition doesn't make answers irreproducible: use only 1 thread
	if (hipThreadIdx_x==0) for (uint32_t idx = 0; idx < num_torsion_genes * cData.dockpars.num_of_atoms; idx += 1) {
#else
	for (uint32_t idx = hipThreadIdx_x; idx < num_torsion_genes * cData.dockpars.num_of_atoms; idx += hipBlockDim_x) {
#endif
		uint32_t rotable_atom_cnt = idx / num_torsion_genes;
		uint32_t rotbond_id = idx - rotable_atom_cnt * num_torsion_genes; // this is a bit cheaper than % (modulo)

		if (rotable_atom_cnt >= cData.pMem_num_rotating_atoms_per_rotbond_const[rotbond_id])
			continue; // Nothing to do

		// Querying ids of atoms belonging to the rotatable bond in question
		int atom1_id = cData.pMem_rotbonds_const[2*rotbond_id];
		int atom2_id = cData.pMem_rotbonds_const[2*rotbond_id+1];

		float3 atomRef_coords;
		atomRef_coords.x = calc_coords[atom1_id].x;
		atomRef_coords.y = calc_coords[atom1_id].y;
		atomRef_coords.z = calc_coords[atom1_id].z;        
        
		float3 rotation_unitvec;
        rotation_unitvec.x = calc_coords[atom2_id].x - atomRef_coords.x;
        rotation_unitvec.y = calc_coords[atom2_id].y - atomRef_coords.y;
        rotation_unitvec.z = calc_coords[atom2_id].z - atomRef_coords.z;
        float l = rnorm3df(rotation_unitvec.x, rotation_unitvec.y, rotation_unitvec.z);
        rotation_unitvec.x *= l;
        rotation_unitvec.y *= l;
        rotation_unitvec.z *= l;

		// Torque of torsions
		uint lig_atom_id = cData.pMem_rotbonds_atoms_const[MAX_NUM_OF_ATOMS*rotbond_id + rotable_atom_cnt];
		float4 torque_tor;
        float3 r, atom_force;

		// Calculating torque on point "A" 
		// They are converted back to Angstroms here
		r.x = (calc_coords[lig_atom_id].x - atomRef_coords.x);
        r.y = (calc_coords[lig_atom_id].y - atomRef_coords.y);
        r.z = (calc_coords[lig_atom_id].z - atomRef_coords.z);


		// Re-using "gradient_inter_*" for total gradient (inter+intra)
		atom_force.x = gradient[lig_atom_id].x; 
		atom_force.y = gradient[lig_atom_id].y;
		atom_force.z = gradient[lig_atom_id].z;

		torque_tor = cross(r, atom_force);
        float torque_on_axis = (rotation_unitvec.x * torque_tor.x  +
                                rotation_unitvec.y * torque_tor.y  +
                                rotation_unitvec.z * torque_tor.z) * cData.dockpars.grid_spacing;

		// Assignment of gene-based gradient
		// - this works because a * (a_1 + a_2 + ... + a_n) = a*a_1 + a*a_2 + ... + a*a_n
		ATOMICADDF32(&gradient_genotype[rotbond_id+6], torque_on_axis * DEG_TO_RAD); /*(M_PI / 180.0f)*/;
	}
    __threadfence();
	__syncthreads();

	#if defined (CONVERT_INTO_ANGSTROM_RADIAN)
	for (uint32_t gene_cnt = hipThreadIdx_x+3; // Only for gene_cnt > 2 means start gene_cnt at 3
		  gene_cnt < cData.dockpars.num_of_genes;
		  gene_cnt+= hipBlockDim_x) {
		gradient_genotype[gene_cnt] *= SCFACTOR_ANGSTROM_RADIAN;
	}
	__threadfence();
    __syncthreads();
	#endif
}



// ============================================================================
// SECTION: Auxiliary Genetic Algorithm Operations
// (Part of unified kernel file - continuous code, not a separate file)
// Helper functions for rotation, mutation, and genetic operators
// ============================================================================

// -------------------------------------------------------
//
// -------------------------------------------------------
inline __device__ uint32_t gpu_rand(
    uint32_t* prng_states
)
//The GPU device function generates a random int
//with a linear congruential generator.
//Each thread (supposing num_of_runs*pop_size blocks and NUM_OF_THREADS_PER_BLOCK threads per block)
//has its own state which is stored in the global memory area pointed by
//prng_states (thread with ID tx in block with ID bx stores its state in prng_states[bx*NUM_OF_THREADS_PER_BLOCK+$
//The random number generator uses the gcc linear congruential generator constants.
{
	uint state;

  	// Current state of the threads own PRNG
  	// state = prng_states[get_group_id(0)*NUM_OF_THREADS_PER_BLOCK + get_local_id(0)];
	state = prng_states[hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x];

	// Calculating next state
  	state = (RAND_A*state+RAND_C);

  	// Saving next state to memory
  	// prng_states[get_group_id(0)*NUM_OF_THREADS_PER_BLOCK + get_local_id(0)] = state;
	prng_states[hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x] = state;

  return state;
}

// -------------------------------------------------------
//
// -------------------------------------------------------
inline __device__ float gpu_randf(
		uint32_t* prng_states
)
//The GPU device function generates a
//random float greater than (or equal to) 0 and less than 1.
//It uses gpu_rand() function.
{
  	float state;

	// State will be between 0 and 1
	state =  ((float)gpu_rand(prng_states) / (float)MAX_UINT)*0.999999f;

  return state;
}

// -------------------------------------------------------
//
// -------------------------------------------------------
inline __device__ void map_angle(float& angle)
// The GPU device function maps
// the input parameter to the interval 0...360
// (supposing that it is an angle).
{
	while (angle >= 360.0f) {
		angle -= 360.0f;
	}

	while (angle < 0.0f) {
		angle += 360.0f;
	}
}

#if 0
// -------------------------------------------------------
//
// -------------------------------------------------------
void gpu_perform_elitist_selection(
					     int    dockpars_pop_size,
				    __global float* restrict dockpars_energies_current,
				    __global float* restrict dockpars_energies_next,
				    __global int*   restrict dockpars_evals_of_new_entities,
					     int    dockpars_num_of_genes,
				    __global float* restrict dockpars_conformations_next,
		       		    __global const float* restrict dockpars_conformations_current,
				    __local  float* best_energies,
				    __local  int*   best_IDs,
				    __local  int*   best_ID
)
//The GPU device function performs elitist selection,
//that is, it looks for the best entity in conformations_current and
//energies_current of the run that corresponds to the block ID,
//and copies it to the place of the first entity in
//conformations_next and energies_next.
{
	int entity_counter;
	int gene_counter;
	float best_energy;

	if (get_local_id(0) < dockpars_pop_size) {
		best_energies[get_local_id(0)] = dockpars_energies_current[get_group_id(0)+get_local_id(0)];
		best_IDs[get_local_id(0)] = get_local_id(0);
	}

	for (entity_counter = NUM_OF_THREADS_PER_BLOCK+get_local_id(0);
	     entity_counter < dockpars_pop_size;
	     entity_counter+= NUM_OF_THREADS_PER_BLOCK) {

	     if (dockpars_energies_current[get_group_id(0)+entity_counter] < best_energies[get_local_id(0)]) {
		best_energies[get_local_id(0)] = dockpars_energies_current[get_group_id(0)+entity_counter];
		best_IDs[get_local_id(0)] = entity_counter;
	     }
	}

       barrier(CLK_LOCAL_MEM_FENCE);

	// This could be implemented with a tree-like structure
	// which may be slightly faster
	if (get_local_id(0) == 0)
	{
		best_energy = best_energies[0];
		best_ID[0] = best_IDs[0];

		for (entity_counter = 1;
		     entity_counter < NUM_OF_THREADS_PER_BLOCK;
		     entity_counter++) {

		     if ((best_energies[entity_counter] < best_energy) && (entity_counter < dockpars_pop_size)) {
			      best_energy = best_energies[entity_counter];
			      best_ID[0] = best_IDs[entity_counter];
		     }
		}

		// Setting energy value of new entity
		dockpars_energies_next[get_group_id(0)] = best_energy;

		// Zero (0) evals were performed for entity selected with elitism (since it was copied only)
		dockpars_evals_of_new_entities[get_group_id(0)] = 0;
	}

	// "best_id" stores the id of the best entity in the population,
	// Copying genotype and energy value to the first entity of new population
	barrier(CLK_LOCAL_MEM_FENCE);

	for (gene_counter = get_local_id(0);
	     gene_counter < dockpars_num_of_genes;
	     gene_counter+= NUM_OF_THREADS_PER_BLOCK) {
	     dockpars_conformations_next[GENOTYPE_LENGTH_IN_GLOBMEM*get_group_id(0)+gene_counter] = dockpars_conformations_current[GENOTYPE_LENGTH_IN_GLOBMEM*get_group_id(0) + GENOTYPE_LENGTH_IN_GLOBMEM*best_ID[0]+gene_counter];
	}
}
#endif


/* ============================================================================
 * CONTINUATION OF UNIFIED FILE - This is still the same single file
 * All sections above and below are part of one continuous implementation
 * ============================================================================ */
 
 
// ============================================================================
// SECTION: Kernel 1 - Initial Population Energy Evaluation
// (Part of unified kernel file - continuous code, not a separate file)
// Calculates energies for all entities in the initial population
// ============================================================================
__global__ void
__launch_bounds__(NUM_OF_THREADS_PER_BLOCK, 1024 / NUM_OF_THREADS_PER_BLOCK)
gpu_calc_initpop_kernel(	
                float* pMem_conformations_current,
                float* pMem_energies_current
)
{
    // Some OpenCL compilers don't allow declaring 
	// local variables within non-kernel functions.
	// These local variables must be declared in a kernel, 
	// and then passed to non-kernel functions.
	__shared__ float3 calc_coords[MAX_NUM_OF_ATOMS];
    __shared__ float sFloatAccumulator;
	float  energy = 0.0f;
	int    run_id = hipBlockIdx_x / cData.dockpars.pop_size;
    float* pGenotype = pMem_conformations_current + hipBlockIdx_x * GENOTYPE_LENGTH_IN_GLOBMEM;

	// =============================================================
	gpu_calc_energy(
            pGenotype,
			energy,
			run_id,
			calc_coords,
            &sFloatAccumulator
			);
	// =============================================================  

    // Write out final energy
	if (hipThreadIdx_x == 0) 
    {
		pMem_energies_current[hipBlockIdx_x] = energy;
		cData.pMem_evals_of_new_entities[hipBlockIdx_x] = 1;
	}
}

void gpu_calc_initpop(uint32_t blocks, uint32_t threadsPerBlock, float* pConformations_current, float* pEnergies_current)
{
    hipLaunchKernelGGL(gpu_calc_initpop_kernel, dim3(blocks), dim3(threadsPerBlock), 0, 0, pConformations_current, pEnergies_current);
    LAUNCHERROR("gpu_calc_initpop_kernel");
#if 0
    hipError_t status;
    status = hipDeviceSynchronize();
    RTERROR(status, "gpu_calc_initpop_kernel");
    status = hipDeviceReset();
    RTERROR(status, "failed to shut down");
    exit(0);
#endif
}


// ============================================================================
// SECTION: Kernel 2 - Evaluation Counter Summation
// (Part of unified kernel file - continuous code, not a separate file)
// Sums evaluation counters across population for performance tracking
// ============================================================================
__global__ void
__launch_bounds__(NUM_OF_THREADS_PER_BLOCK, 1024 / NUM_OF_THREADS_PER_BLOCK)
gpu_sum_evals_kernel()
//The GPU global function sums the evaluation counter states
//which are stored in evals_of_new_entities array foreach entity,
//calculates the sums for each run and stores it in evals_of_runs array.
//The number of blocks which should be started equals to num_of_runs,
//since each block performs the summation for one run.
{
    
    __shared__ int sSum_evals;
	int partsum_evals = 0;
    int* pEvals_of_new_entities = cData.pMem_evals_of_new_entities + hipBlockIdx_x * cData.dockpars.pop_size;
  	for (int entity_counter = hipThreadIdx_x;
	     entity_counter < cData.dockpars.pop_size;
	     entity_counter += hipBlockDim_x) 
    {
		partsum_evals += pEvals_of_new_entities[entity_counter];
	}

      
    // Perform warp-wise reduction
    REDUCEINTEGERSUM(partsum_evals, &sSum_evals);
    if (hipThreadIdx_x == 0)
    {
        cData.pMem_gpu_evals_of_runs[hipBlockIdx_x] += sSum_evals;
    }
}

void gpu_sum_evals(uint32_t blocks, uint32_t threadsPerBlock)
{
    hipLaunchKernelGGL(gpu_sum_evals_kernel, dim3(blocks), dim3(threadsPerBlock), 0, 0);
    LAUNCHERROR("gpu_sum_evals_kernel");
#if 0
    hipError_t status;
    //status = hipDeviceSynchronize();
    RTERROR(status, "gpu_sum_evals_kernel");
   // status = hipDeviceReset();
    RTERROR(status, "failed to shut down");
    exit(0);
#endif
}


// ============================================================================
// SECTION: Kernel 3 - Local Search (Solis-Wets Algorithm)
// (Part of unified kernel file - continuous code, not a separate file)
// Performs local search optimization on selected population entities
// ============================================================================
// if defined, new (experimental) SW genotype moves that are dependent
// on nr of atoms and nr of torsions of ligand are used
#define SWAT3 // Third set of Solis-Wets hyperparameters by Andreas Tillack

__global__ void
__launch_bounds__(NUM_OF_THREADS_PER_BLOCK, 1024 / NUM_OF_THREADS_PER_BLOCK)
gpu_perform_LS_kernel(		
            float* pMem_conformations_next,
            float* pMem_energies_next

)
//The GPU global function performs local search on the pre-defined entities of conformations_next.
//The number of blocks which should be started equals to num_of_lsentities*num_of_runs.
//This way the first num_of_lsentities entity of each population will be subjected to local search
//(and each block carries out the algorithm for one entity).
//Since the first entity is always the best one in the current population,
//it is always tested according to the ls probability, and if it not to be
//subjected to local search, the entity with ID num_of_lsentities is selected instead of the first one (with ID 0).
{
	// Some OpenCL compilers don't allow declaring 
	// local variables within non-kernel functions.
	// These local variables must be declared in a kernel, 
	// and then passed to non-kernel functions.
	__shared__ float genotype_candidate[ACTUAL_GENOTYPE_LENGTH];
	__shared__ float genotype_deviate  [ACTUAL_GENOTYPE_LENGTH];
	__shared__ float genotype_bias     [ACTUAL_GENOTYPE_LENGTH];
    __shared__ float rho;
	__shared__ int   cons_succ;
	__shared__ int   cons_fail;
	__shared__ int   iteration_cnt;
	__shared__ int   evaluation_cnt;
	__shared__ float3 calc_coords[MAX_NUM_OF_ATOMS];
	__shared__ float offspring_genotype[ACTUAL_GENOTYPE_LENGTH];
	__shared__ float offspring_energy;
    __shared__ float sFloatAccumulator;
	__shared__ int entity_id;
	float candidate_energy;
    int run_id;

	// Determining run ID and entity ID
	// Initializing offspring genotype
    run_id = hipBlockIdx_x / cData.dockpars.num_of_lsentities;
	if (hipThreadIdx_x == 0)
	{
        entity_id = hipBlockIdx_x % cData.dockpars.num_of_lsentities;

		// Since entity 0 is the best one due to elitism,
		// it should be subjected to random selection
		if (entity_id == 0) {
			// If entity 0 is not selected according to LS-rate,
			// choosing an other entity
			if (100.0f*gpu_randf(cData.pMem_prng_states) > cData.dockpars.lsearch_rate) {
				entity_id = cData.dockpars.num_of_lsentities;					
			}
		}

		offspring_energy = pMem_energies_next[run_id*cData.dockpars.pop_size+entity_id];
		rho = 1.0f;
		cons_succ = 0;
		cons_fail = 0;
		iteration_cnt = 0;
		evaluation_cnt = 0;        
	}
    __threadfence();
    __syncthreads();

    size_t offset = (run_id * cData.dockpars.pop_size + entity_id) * GENOTYPE_LENGTH_IN_GLOBMEM;
	for (uint32_t gene_counter = hipThreadIdx_x;
	     gene_counter < cData.dockpars.num_of_genes;
	     gene_counter+= hipBlockDim_x) {
        offspring_genotype[gene_counter] = pMem_conformations_next[offset + gene_counter];
		genotype_bias[gene_counter] = 0.0f;
	}
    __threadfence();
	__syncthreads();
    

#ifdef SWAT3
	float lig_scale = 1.0f/sqrt((float)cData.dockpars.num_of_atoms);
	float gene_scale = 1.0f/sqrt((float)cData.dockpars.num_of_genes);
#endif
	while ((iteration_cnt < cData.dockpars.max_num_of_iters) && (rho > cData.dockpars.rho_lower_bound))
	{
		// New random deviate
		for (uint32_t gene_counter = hipThreadIdx_x;
		     gene_counter < cData.dockpars.num_of_genes;
		     gene_counter+= hipBlockDim_x)
		{
#ifdef SWAT3
			genotype_deviate[gene_counter] = rho*(2*gpu_randf(cData.pMem_prng_states)-1)*(gpu_randf(cData.pMem_prng_states) < gene_scale);

			// Translation genes
			if (gene_counter < 3) {
				genotype_deviate[gene_counter] *= cData.dockpars.base_dmov_mul_sqrt3;
			}
			// Orientation and torsion genes
			else {
				if (gene_counter < 6) {
					genotype_deviate[gene_counter] *= cData.dockpars.base_dang_mul_sqrt3 * lig_scale;
				} else {
					genotype_deviate[gene_counter] *= cData.dockpars.base_dang_mul_sqrt3 * gene_scale;
				}
			}
#else
			genotype_deviate[gene_counter] = rho*(2*gpu_randf(cData.pMem_prng_states)-1)*(gpu_randf(cData.pMem_prng_states)<0.3f);

			// Translation genes
			if (gene_counter < 3) {
				genotype_deviate[gene_counter] *= cData.dockpars.base_dmov_mul_sqrt3;
			}
			// Orientation and torsion genes
			else {
				genotype_deviate[gene_counter] *= cData.dockpars.base_dang_mul_sqrt3;
			}
#endif
		}

		// Generating new genotype candidate
		for (uint32_t gene_counter = hipThreadIdx_x;
		     gene_counter < cData.dockpars.num_of_genes;
		     gene_counter+= hipBlockDim_x) {
			   genotype_candidate[gene_counter] = offspring_genotype[gene_counter] + 
							      genotype_deviate[gene_counter]   + 
							      genotype_bias[gene_counter];
		}

		// Evaluating candidate
        __threadfence();
        __syncthreads();

		// ==================================================================
		gpu_calc_energy(
                genotype_candidate,
                candidate_energy,
                run_id,
                calc_coords,
                &sFloatAccumulator
				);
		// =================================================================

		if (hipThreadIdx_x == 0) {
			evaluation_cnt++;
		}
        __threadfence();
        __syncthreads();

		if (candidate_energy < offspring_energy)	// If candidate is better, success
		{
			for (uint32_t gene_counter = hipThreadIdx_x;
			     gene_counter < cData.dockpars.num_of_genes;
			     gene_counter+= hipBlockDim_x)
			{
				// Updating offspring_genotype
				offspring_genotype[gene_counter] = genotype_candidate[gene_counter];

				// Updating genotype_bias
				genotype_bias[gene_counter] = 0.6f*genotype_bias[gene_counter] + 0.4f*genotype_deviate[gene_counter];
			}

			// Work-item 0 will overwrite the shared variables
			// used in the previous if condition
			__threadfence();
            __syncthreads();

			if (hipThreadIdx_x == 0)
			{
				offspring_energy = candidate_energy;
				cons_succ++;
				cons_fail = 0;
			}
		}
		else	// If candidate is worser, check the opposite direction
		{
			// Generating the other genotype candidate
			for (uint32_t gene_counter = hipThreadIdx_x;
			     gene_counter < cData.dockpars.num_of_genes;
			     gene_counter+= hipBlockDim_x) {
				   genotype_candidate[gene_counter] = offspring_genotype[gene_counter] - 
								      genotype_deviate[gene_counter] - 
								      genotype_bias[gene_counter];
			}

			// Evaluating candidate
			__threadfence();
            __syncthreads();

			// =================================================================
			gpu_calc_energy(
                genotype_candidate,
                candidate_energy,
                run_id,
                calc_coords,
                &sFloatAccumulator
            );
			// =================================================================

			if (hipThreadIdx_x == 0) {
				evaluation_cnt++;

				#if defined (DEBUG_ENERGY_KERNEL)
				printf("%-18s [%-5s]---{%-5s}   [%-10.8f]---{%-10.8f}\n", "-ENERGY-KERNEL3-", "GRIDS", "INTRA", partial_interE[0], partial_intraE[0]);
				#endif
			}
            __threadfence();
            __syncthreads();

			if (candidate_energy < offspring_energy) // If candidate is better, success
			{
				for (uint32_t gene_counter = hipThreadIdx_x;
				     gene_counter < cData.dockpars.num_of_genes;
			       	     gene_counter+= hipBlockDim_x)
				{
					// Updating offspring_genotype
					offspring_genotype[gene_counter] = genotype_candidate[gene_counter];

					// Updating genotype_bias
					genotype_bias[gene_counter] = 0.6f*genotype_bias[gene_counter] - 0.4f*genotype_deviate[gene_counter];
				}

				// Work-item 0 will overwrite the shared variables
				// used in the previous if condition
                __threadfence();
                __syncthreads();

				if (hipThreadIdx_x == 0)
				{
					offspring_energy = candidate_energy;
					cons_succ++;
					cons_fail = 0;
				}
			}
			else	// Failure in both directions
			{
				for (uint32_t gene_counter = hipThreadIdx_x;
				     gene_counter < cData.dockpars.num_of_genes;
				     gene_counter+= hipBlockDim_x)
					   // Updating genotype_bias
					   genotype_bias[gene_counter] = 0.5f*genotype_bias[gene_counter];

				if (hipThreadIdx_x == 0)
				{
					cons_succ = 0;
					cons_fail++;
				}
			}
		}

		// Changing rho if needed
		if (hipThreadIdx_x == 0)
		{
			iteration_cnt++;

			if (cons_succ >= cData.dockpars.cons_limit)
			{
				rho *= LS_EXP_FACTOR;
				cons_succ = 0;
			}
			else
				if (cons_fail >= cData.dockpars.cons_limit)
				{
					rho *= LS_CONT_FACTOR;
					cons_fail = 0;
				}
		}
        __threadfence();
        __syncthreads();
	}

	// Updating eval counter and energy
	if (hipThreadIdx_x == 0) {
		cData.pMem_evals_of_new_entities[run_id*cData.dockpars.pop_size+entity_id] += evaluation_cnt;
		pMem_energies_next[run_id*cData.dockpars.pop_size+entity_id] = offspring_energy;
	}

	// Mapping torsion angles and writing out results
    offset = (run_id*cData.dockpars.pop_size+entity_id)*GENOTYPE_LENGTH_IN_GLOBMEM;
	for (uint32_t gene_counter = hipThreadIdx_x;
	     gene_counter < cData.dockpars.num_of_genes;
	     gene_counter+= hipBlockDim_x) {
        if (gene_counter >= 3) {
		    map_angle(offspring_genotype[gene_counter]);
		}
        pMem_conformations_next[offset + gene_counter] = offspring_genotype[gene_counter];
	}
}


void gpu_perform_LS(
    uint32_t blocks,
    uint32_t threads,
    float* pMem_conformations_next,
	float* pMem_energies_next
)
{
    //size_t sz_shared = (9 * cpuData.dockpars.num_of_atoms + 5 * cpuData.dockpars.num_of_genes) * sizeof(float);
    hipLaunchKernelGGL(gpu_perform_LS_kernel, dim3(blocks), dim3(threads), 0, 0, pMem_conformations_next, pMem_energies_next);
    LAUNCHERROR("gpu_perform_LS_kernel");     
#if 0
    hipError_t status;
    status = hipDeviceSynchronize();
    RTERROR(status, "gpu_perform_LS_kernel");
    status = hipDeviceReset();
    RTERROR(status, "failed to shut down");
    exit(0);
#endif
}


// ============================================================================
// SECTION: Kernel 4 - Genetic Operations and Population Generation
// (Part of unified kernel file - continuous code, not a separate file)
// Implements elitism, selection, crossover, mutation, and energy evaluation
// ============================================================================
//#define DEBUG_ENERGY_KERNEL4

__global__ void
__launch_bounds__(NUM_OF_THREADS_PER_BLOCK, 1024 / NUM_OF_THREADS_PER_BLOCK)
gpu_gen_and_eval_newpops_kernel(
    float* pMem_conformations_current,
    float* pMem_energies_current,
    float* pMem_conformations_next,
    float* pMem_energies_next
)
//The GPU global function
{
	// Some OpenCL compilers don't allow declaring 
	// local variables within non-kernel functions.
	// These local variables must be declared in a kernel, 
	// and then passed to non-kernel functions.
	__shared__ float offspring_genotype[ACTUAL_GENOTYPE_LENGTH];
	__shared__ int parent_candidates[4];
	__shared__ float candidate_energies[4];
	__shared__ int parents[2];
	__shared__ int covr_point[2];
	__shared__ float randnums[10];
    __shared__ float sBestEnergy[64];   	 //array of warpSize  cData.warpsize
    __shared__ int sBestID[64];   		 //array of warpSize
	__shared__ float3 calc_coords[MAX_NUM_OF_ATOMS];
    __shared__ float sFloatAccumulator;
	int run_id;    
	int temp_covr_point;
	float energy;
    int bestID; 
	// In this case this compute-unit is responsible for elitist selection
	if ((hipBlockIdx_x % cData.dockpars.pop_size) == 0) {
        // Find and copy best member of population to position 0
        if (hipThreadIdx_x < cData.dockpars.pop_size)
        {
            bestID = hipBlockIdx_x + hipThreadIdx_x;
            energy = pMem_energies_current[hipBlockIdx_x + hipThreadIdx_x];
        }
        else
        {
            bestID = -1;
            energy = FLT_MAX;
        }
        
        // Scan through population (we already picked up a blockDim's worth above so skip)
        for (int i = hipBlockIdx_x + hipBlockDim_x + hipThreadIdx_x; i < hipBlockIdx_x + cData.dockpars.pop_size; i += hipBlockDim_x)
        {
            float e = pMem_energies_current[i];
            if (e < energy)
            {
                bestID = i;
                energy = e;
            }
        }
        
        // Reduce to shared memory by warp
        int tgx = hipThreadIdx_x & cData.warpmask;
        WARPMINIMUM2(tgx, energy, bestID);
        int warpID = hipThreadIdx_x >> cData.warpbits;
        if (tgx == 0)
        {
            sBestID[warpID] = bestID;
            sBestEnergy[warpID] = fminf(MAXENERGY, energy);
        }
        __threadfence();
        __syncthreads();
               
        // Perform final reduction in warp 0
        if (warpID == 0)
        {
            int blocks = hipBlockDim_x / cData.warpsize;   //hipWarpSize may work, warp size = 64 on AMD GCN /* cudaDeviceProp props; cudaGetDeviceProperties(&props, deviceID); int w = props.warpSize;*/
            if (tgx < blocks)
            {
                bestID = sBestID[tgx];
                energy = sBestEnergy[tgx];
            }
            else
            {
                bestID = -1;
                energy = FLT_MAX;
            }
            WARPMINIMUM2(tgx, energy, bestID);     
            
            if (tgx == 0)
            {
                pMem_energies_next[hipBlockIdx_x] = energy;
                cData.pMem_evals_of_new_entities[hipBlockIdx_x] = 0;
                sBestID[0] = bestID;
            }
        }
        __threadfence();
        __syncthreads();
        
        // Copy best genome to next generation
        int dOffset = hipBlockIdx_x * GENOTYPE_LENGTH_IN_GLOBMEM;
        int sOffset = sBestID[0] * GENOTYPE_LENGTH_IN_GLOBMEM;
        for (int i = hipThreadIdx_x ; i < cData.dockpars.num_of_genes; i += hipBlockDim_x)
        {
            pMem_conformations_next[dOffset + i] = pMem_conformations_current[sOffset + i];
        }
	}
	else
	{
		// Generating the following random numbers: 
		// [0..3] for parent candidates,
		// [4..5] for binary tournaments, [6] for deciding crossover,
		// [7..8] for crossover points, [9] for local search
		for (uint32_t gene_counter = hipThreadIdx_x;
		     gene_counter < 10;
		     gene_counter += hipBlockDim_x) {
			 randnums[gene_counter] = gpu_randf(cData.pMem_prng_states);
		}
#if 0
        if ((hipThreadIdx_x == 0) && (hipBlockIdx_x == 1))
        {
            printf("%06d ", hipBlockIdx_x);
            for (int i = 0; i < 10; i++)
                printf("%12.6f ", randnums[i]);
            printf("\n");
        }
#endif
		// Determining run ID
        run_id = hipBlockIdx_x / cData.dockpars.pop_size;
        __threadfence();
        __syncthreads();


		if (hipThreadIdx_x < 4)	//it is not ensured that the four candidates will be different...
		{
			parent_candidates[hipThreadIdx_x]  = (int) (cData.dockpars.pop_size*randnums[hipThreadIdx_x]); //using randnums[0..3]
			candidate_energies[hipThreadIdx_x] = pMem_energies_current[run_id*cData.dockpars.pop_size+parent_candidates[hipThreadIdx_x]];
		}
        __threadfence();
        __syncthreads();

		if (hipThreadIdx_x < 2) 
		{
			// Notice: dockpars_tournament_rate was scaled down to [0,1] in host
			// to reduce number of operations in device
			if (candidate_energies[2*hipThreadIdx_x] < candidate_energies[2*hipThreadIdx_x+1])
            {
				if (/*100.0f**/randnums[4+hipThreadIdx_x] < cData.dockpars.tournament_rate) {		//using randnum[4..5]
					parents[hipThreadIdx_x] = parent_candidates[2*hipThreadIdx_x];
				}
				else {
					parents[hipThreadIdx_x] = parent_candidates[2*hipThreadIdx_x+1];
				}
            }
			else
            {
				if (/*100.0f**/randnums[4+hipThreadIdx_x] < cData.dockpars.tournament_rate) {
					parents[hipThreadIdx_x] = parent_candidates[2*hipThreadIdx_x+1];
				}
				else {
					parents[hipThreadIdx_x] = parent_candidates[2*hipThreadIdx_x];
				}
            }
		}
        __threadfence();
        __syncthreads();

		// Performing crossover
		// Notice: dockpars_crossover_rate was scaled down to [0,1] in host
		// to reduce number of operations in device
		if (/*100.0f**/randnums[6] < cData.dockpars.crossover_rate)	// Using randnums[6]
		{
			if (hipThreadIdx_x < 2) {
				// Using randnum[7..8]
				covr_point[hipThreadIdx_x] = (int) ((cData.dockpars.num_of_genes-1)*randnums[7+hipThreadIdx_x]);
			}
            __threadfence();
            __syncthreads();
			
			// covr_point[0] should store the lower crossover-point
			if (hipThreadIdx_x == 0) {
				if (covr_point[1] < covr_point[0]) {
					temp_covr_point = covr_point[1];
					covr_point[1]   = covr_point[0];
					covr_point[0]   = temp_covr_point;
				}
			}

            __threadfence();
            __syncthreads();

			for (uint32_t gene_counter = hipThreadIdx_x;
			     gene_counter < cData.dockpars.num_of_genes;
			     gene_counter+= hipBlockDim_x)
			{
				// Two-point crossover
				if (covr_point[0] != covr_point[1]) 
				{
					if ((gene_counter <= covr_point[0]) || (gene_counter > covr_point[1]))
						offspring_genotype[gene_counter] = pMem_conformations_current[(run_id*cData.dockpars.pop_size+parents[0])*GENOTYPE_LENGTH_IN_GLOBMEM+gene_counter];
					else
						offspring_genotype[gene_counter] = pMem_conformations_current[(run_id*cData.dockpars.pop_size+parents[1])*GENOTYPE_LENGTH_IN_GLOBMEM+gene_counter];
				}
				// Single-point crossover
				else
				{									             
					if (gene_counter <= covr_point[0])
						offspring_genotype[gene_counter] = pMem_conformations_current[(run_id*cData.dockpars.pop_size+parents[0])*GENOTYPE_LENGTH_IN_GLOBMEM+gene_counter];
					else
						offspring_genotype[gene_counter] = pMem_conformations_current[(run_id*cData.dockpars.pop_size+parents[1])*GENOTYPE_LENGTH_IN_GLOBMEM+gene_counter];
				}
			}
		}
		else	//no crossover
		{
            for (uint32_t gene_counter = hipThreadIdx_x;
			     gene_counter < cData.dockpars.num_of_genes;
			     gene_counter+= hipBlockDim_x)
            {
                offspring_genotype[gene_counter] = pMem_conformations_current[(run_id*cData.dockpars.pop_size+parents[0])*GENOTYPE_LENGTH_IN_GLOBMEM + gene_counter];
            }
		} // End of crossover

        __threadfence();
        __syncthreads();

		// Performing mutation
		for (uint32_t gene_counter = hipThreadIdx_x;
		     gene_counter < cData.dockpars.num_of_genes;
		     gene_counter+= hipBlockDim_x)
		{
			// Notice: dockpars_mutation_rate was scaled down to [0,1] in host
			// to reduce number of operations in device
			if (/*100.0f**/gpu_randf(cData.pMem_prng_states) < cData.dockpars.mutation_rate)
			{
				// Translation genes
				if (gene_counter < 3) {
					offspring_genotype[gene_counter] += cData.dockpars.abs_max_dmov*(2*gpu_randf(cData.pMem_prng_states)-1);
				}
				// Orientation and torsion genes
				else {
					offspring_genotype[gene_counter] += cData.dockpars.abs_max_dang*(2*gpu_randf(cData.pMem_prng_states)-1);
					map_angle(offspring_genotype[gene_counter]);
				}

			}
		} // End of mutation

		// Calculating energy of new offspring
        __threadfence();
        __syncthreads();
        gpu_calc_energy(
            offspring_genotype,
			energy,
			run_id,
			calc_coords,
            &sFloatAccumulator
		);
        
        
        if (hipThreadIdx_x == 0) {
            pMem_energies_next[hipBlockIdx_x] = energy;
            cData.pMem_evals_of_new_entities[hipBlockIdx_x] = 1;

			#if defined (DEBUG_ENERGY_KERNEL4)
			printf("%-18s [%-5s]---{%-5s}   [%-10.8f]---{%-10.8f}\n", "-ENERGY-KERNEL4-", "GRIDS", "INTRA", interE, intraE);
			#endif
        }


		// Copying new offspring to next generation
        for (uint32_t gene_counter = hipThreadIdx_x;
		     gene_counter < cData.dockpars.num_of_genes;
		     gene_counter+= hipBlockDim_x)
        {
            pMem_conformations_next[hipBlockIdx_x * GENOTYPE_LENGTH_IN_GLOBMEM + gene_counter] = offspring_genotype[gene_counter];
        }        
    }
#if 0
    if ((hipThreadIdx_x == 0) && (hipBlockIdx_x == 0))
    {
        printf("%06d %16.8f ", hipBlockIdx_x, pMem_energies_next[hipBlockIdx_x]);
        for (int i = 0; i < cData.dockpars.num_of_genes; i++)
            printf("%12.6f ", pMem_conformations_next[GENOTYPE_LENGTH_IN_GLOBMEM*hipBlockIdx_x + i]);
    }
#endif
}


void gpu_gen_and_eval_newpops(
    uint32_t blocks,
    uint32_t threadsPerBlock,
    float* pMem_conformations_current,
    float* pMem_energies_current,
    float* pMem_conformations_next,
    float* pMem_energies_next
)
{
    hipLaunchKernelGGL(gpu_gen_and_eval_newpops_kernel, dim3(blocks), dim3(threadsPerBlock), 0, 0, pMem_conformations_current, pMem_energies_current, pMem_conformations_next, pMem_energies_next);
    LAUNCHERROR("gpu_gen_and_eval_newpops_kernel");    
#if 0
    hipError_t status;
    status = hipDeviceSynchronize();
    RTERROR(status, "gpu_gen_and_eval_newpops_kernel");
    status = hipDeviceReset();
    RTERROR(status, "failed to shut down");
    exit(0);
#endif   
}

/* ============================================================================
 * END OF UNIFIED MINIMDOCK KERNEL FILE (HIP VERSION)
 * This entire file is one continuous implementation that must be regenerated
 * completely when making any modifications. All kernel implementations above
 * are interdependent parts of a single codebase.
 * ============================================================================ */