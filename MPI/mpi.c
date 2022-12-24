/*
srun --reservation=fri mpicc -lm mpi.c -o mpi && srun --mpi=pmix -N2 -n32 --constraint=AMD --reservation=fri mpi
*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>

#define X 0
#define Y 1
#define Z 2

typedef double vect_t[3];
const double G = 6.673e-11;

int my_rank, comm_sz;
MPI_Comm comm;
MPI_Datatype vect_mpi_t;
MPI_Datatype cyclic_mpi_t;

vect_t *vel;
vect_t *pos;

void Build_cyclic_mpi_type(int loc_n)
{
    MPI_Datatype temp_mpi_t;
    MPI_Aint lb, extent;

    MPI_Type_vector(loc_n, 1, comm_sz, vect_mpi_t, &temp_mpi_t);
    MPI_Type_get_extent(vect_mpi_t, &lb, &extent);
    MPI_Type_create_resized(temp_mpi_t, lb, extent, &cyclic_mpi_t);
    MPI_Type_commit(&cyclic_mpi_t);
}

void Gen_init_cond(double masses[], vect_t loc_pos[], vect_t loc_vel[], int n, int loc_n)
{
    int part;
    double mass = 2.0e24;
    double gap = 9.0e4;
    double speed = 3.0e1;

    if (my_rank == 0)
    {
        for (part = 0; part < n; part++)
        {
            masses[part] = mass;
            pos[part][X] = part * gap;
            pos[part][Y] = 0.0;
            pos[part][Z] = 0.0;
            vel[part][X] = 0.0;
            vel[part][Z] = 0.0;

            if (part % 2 == 0)
                vel[part][Y] = speed;
            else
                vel[part][Y] = -speed;
        }
    }

    MPI_Bcast(masses, n, MPI_DOUBLE, 0, comm);
    MPI_Scatter(pos, 1, cyclic_mpi_t, loc_pos, loc_n, vect_mpi_t, 0, comm);
    MPI_Scatter(vel, 1, cyclic_mpi_t, loc_vel, loc_n, vect_mpi_t, 0, comm);
}

void Output_state(vect_t loc_pos[], vect_t loc_vel[], int n, int loc_n)
{
    int part;
    MPI_Gather(loc_pos, loc_n, vect_mpi_t, pos, 1, cyclic_mpi_t, 0, comm);
    MPI_Gather(loc_vel, loc_n, vect_mpi_t, vel, 1, cyclic_mpi_t, 0, comm);

    if (my_rank == 0)
    {

        for (part = 0; part < n; part++)
        {
            printf("%f %f %f\n", pos[part][X], pos[part][Y], pos[part][Z]);
        }
        printf("\n");
    }
}

int Local_to_global(int loc_part, int proc_rk, int proc_count)
{
    return loc_part * proc_count + proc_rk;
}

int Global_to_local(int gbl_part, int proc_rk, int proc_count)
{
    return (gbl_part - proc_rk) / proc_count;
}

int First_index(int gbl1, int rk1, int rk2, int proc_count)
{
    if (rk1 < rk2)
        return gbl1 + (rk2 - rk1);
    else
        return gbl1 + (rk2 - rk1) + proc_count;
}

void Compute_force_pair(double m1, double m2, vect_t pos1, vect_t pos2, vect_t force1, vect_t force2)
{
    double mg;
    vect_t f_part_k;
    double len, len_3, fact;

    f_part_k[X] = pos1[X] - pos2[X];
    f_part_k[Y] = pos1[Y] - pos2[Y];
    f_part_k[Z] = pos1[Z] - pos2[Z];

    len = sqrt(f_part_k[X] * f_part_k[X] + f_part_k[Y] * f_part_k[Y] + f_part_k[Z] * f_part_k[Z]);
    len_3 = len * len * len;
    mg = -G * m1 * m2;
    fact = mg / len_3;

    f_part_k[X] *= fact;
    f_part_k[Y] *= fact;
    f_part_k[Z] *= fact;

    force1[X] += f_part_k[X];
    force1[Y] += f_part_k[Y];
    force1[Z] += f_part_k[Z];

    force2[X] -= f_part_k[X];
    force2[Y] -= f_part_k[Y];
    force2[Z] -= f_part_k[Z];
}

void Compute_proc_forces(double masses[], vect_t tmp_data[], vect_t loc_forces[], vect_t pos1[], int loc_n1, int rk1, int loc_n2, int rk2, int n, int p)
{
    int loc_part1, loc_part2;
    int gbl_part1, gbl_part2;

    for (gbl_part1 = rk1, loc_part1 = 0; loc_part1 < loc_n1; loc_part1++, gbl_part1 += p)
    {
        for (gbl_part2 = First_index(gbl_part1, rk1, rk2, p), loc_part2 = Global_to_local(gbl_part2, rk2, p); loc_part2 < loc_n2; loc_part2++, gbl_part2 += p)
        {
            Compute_force_pair(masses[gbl_part1], masses[gbl_part2], pos1[loc_part1], tmp_data[loc_part2], loc_forces[loc_part1], tmp_data[loc_n2 + loc_part2]);
        }
    }
}

void Compute_forces(double masses[], vect_t tmp_data[], vect_t loc_forces[], vect_t loc_pos[], int n, int loc_n)
{
    int src, dest;
    int i, other_proc, loc_part;

    MPI_Status status;
    src = (my_rank + 1) % comm_sz;
    dest = (my_rank - 1 + comm_sz) % comm_sz;

    memcpy(tmp_data, loc_pos, loc_n * sizeof(vect_t));
    memset(tmp_data + loc_n, 0, loc_n * sizeof(vect_t));
    memset(loc_forces, 0, loc_n * sizeof(vect_t));
    Compute_proc_forces(masses, tmp_data, loc_forces, loc_pos, loc_n, my_rank, loc_n, my_rank, n, comm_sz);

    for (i = 1; i < comm_sz; i++)
    {
        other_proc = (my_rank + i) % comm_sz;
        MPI_Sendrecv_replace(tmp_data, 2 * loc_n, vect_mpi_t, dest, 0, src, 0, comm, &status);
        Compute_proc_forces(masses, tmp_data, loc_forces, loc_pos, loc_n, my_rank, loc_n, other_proc, n, comm_sz);
    }

    MPI_Sendrecv_replace(tmp_data, 2 * loc_n, vect_mpi_t, dest, 0, src, 0, comm, &status);

    for (loc_part = 0; loc_part < loc_n; loc_part++)
    {
        loc_forces[loc_part][X] += tmp_data[loc_n + loc_part][X];
        loc_forces[loc_part][Y] += tmp_data[loc_n + loc_part][Y];
        loc_forces[loc_part][Z] += tmp_data[loc_n + loc_part][Z];
    }
}

void Update_part(int loc_part, double masses[], vect_t loc_forces[], vect_t loc_pos[], vect_t loc_vel[], int n, int loc_n, double delta_t)
{
    int part;
    double fact;

    part = my_rank * loc_n + loc_part;
    fact = delta_t / masses[part];

    loc_pos[loc_part][X] += delta_t * loc_vel[loc_part][X];
    loc_pos[loc_part][Y] += delta_t * loc_vel[loc_part][Y];
    loc_pos[loc_part][Z] += delta_t * loc_vel[loc_part][Z];

    loc_vel[loc_part][X] += fact * loc_forces[loc_part][X];
    loc_vel[loc_part][Y] += fact * loc_forces[loc_part][Y];
    loc_vel[loc_part][Z] += fact * loc_forces[loc_part][Z];
}

int main(int argc, char *argv[])
{
    int n = 64;             /* Total number of particles     */
    int loc_n;              /* Number of my particles        */
    int n_steps = 50000;    /* Number of timesteps           */
    int step = 0;           /* Current step                  */
    int output_freq = 1;    /* Frequency of output           */
    double delta_t = 0.01;  /* Size of timestep              */
    double t = 0;           /* Current Time                  */
    double *masses;         /* All the masses                */

    vect_t *loc_pos;        /* Positions of my particles     */
    vect_t *tmp_data;       /* Received positions and forces */
    vect_t *loc_vel;        /* Velocities of my particles    */
    vect_t *loc_forces;     /* Forces on my particles        */

    int loc_part;
    double start, finish;

    MPI_Init(&argc, &argv);
    comm = MPI_COMM_WORLD;
    MPI_Comm_size(comm, &comm_sz);
    MPI_Comm_rank(comm, &my_rank);

    MPI_Bcast(&n, 1, MPI_INT, 0, comm);
    MPI_Bcast(&n_steps, 1, MPI_INT, 0, comm);
    MPI_Bcast(&delta_t, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&output_freq, 1, MPI_INT, 0, comm);

    loc_n = n / comm_sz; /* n should be evenly divisible by comm_sz */
    masses = malloc(n * sizeof(double));
    tmp_data = malloc(2 * loc_n * sizeof(vect_t));
    loc_forces = malloc(loc_n * sizeof(vect_t));
    loc_pos = malloc(loc_n * sizeof(vect_t));
    loc_vel = malloc(loc_n * sizeof(vect_t));

    if (my_rank == 0)
    {
        pos = malloc(n * sizeof(vect_t));
        vel = malloc(n * sizeof(vect_t));
    }

    MPI_Type_contiguous(3, MPI_DOUBLE, &vect_mpi_t);
    MPI_Type_commit(&vect_mpi_t);
    Build_cyclic_mpi_type(loc_n);
    Gen_init_cond(masses, loc_pos, loc_vel, n, loc_n);
    //Output_state(loc_pos, loc_vel, n, loc_n);
    start = MPI_Wtime();
    for (step = 1; step <= n_steps; step++)
    {
        t = step * delta_t;
        Compute_forces(masses, tmp_data, loc_forces, loc_pos, n, loc_n);
        for (loc_part = 0; loc_part < loc_n; loc_part++)
            Update_part(loc_part, masses, loc_forces, loc_pos, loc_vel, n, loc_n, delta_t);
    }
    finish = MPI_Wtime();
    Output_state(loc_pos, loc_vel, n, loc_n);


    //if (my_rank == 0)
        //printf("Elapsed time = %e seconds\n", finish - start);

    MPI_Type_free(&vect_mpi_t);
    MPI_Type_free(&cyclic_mpi_t);

    free(masses);
    free(tmp_data);
    free(loc_forces);
    free(loc_pos);
    free(loc_vel);

    if (my_rank == 0)
    {
        free(pos);
        free(vel);
    }

    MPI_Finalize();
    return 0;
}
