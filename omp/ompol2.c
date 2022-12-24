
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#define X 0
#define Y 1
#define Z 2
const double G = 6.673e-11;
typedef double vect_t[3]; /* Vector type for position, etc. */
struct particle_s
{
    double m; /* Mass     */
    vect_t s; /* Position */
    vect_t v; /* Velocity */
};
void Output_state(struct particle_s curr[], int n)
{
    int part;
    for (part = 0; part < n; part++)
    {
        printf("%f %f %f\n", curr[part].s[X], curr[part].s[Y], curr[part].s[Z]);
    }
}
void Gen_init_cond(struct particle_s curr[], int n)
{
    int part;
    double mass = 5.0e24;
    double gap = 1.0e5;
    double speed = 3.0e4;
    for (part = 0; part < n; part++)
    {
        curr[part].m = mass;
        curr[part].s[X] = part * gap;
        curr[part].s[Y] = 0.0;
        curr[part].s[Z] = 1.0e5 - part * (2.0e5);
        curr[part].v[X] = 0.0;
        curr[part].v[Z] = 0.0;
        if (part % 2 == 0)
        {
            curr[part].v[Y] = speed;
            curr[part].v[X] = 1000;
        }
        else
            curr[part].v[Y] = -speed;
    }
}
void Compute_force(int part, vect_t forces[], struct particle_s curr[], int n)
{
    int k;
    double mg;
    vect_t f_part_k;
    double len, len_3, fact;
    forces[part][X] = 0.0;
    forces[part][Y] = 0.0;
    forces[part][Z] = 0.0;
    for (k = part + 1; k < n; k++)
    {
        /* Compute force on part due to k */
        f_part_k[X] = curr[part].s[X] - curr[k].s[X];
        f_part_k[Y] = curr[part].s[Y] - curr[k].s[Y];
        f_part_k[Z] = curr[part].s[Z] - curr[k].s[Z];
        len = sqrt(f_part_k[X] * f_part_k[X] + f_part_k[Y] * f_part_k[Y] + f_part_k[Z] * f_part_k[Z]);
        len_3 = len * len * len + 1e-12; // TU JE DODAN NAS EPSILON DA SE IZOGNEMO IF STAVKU
        mg = -G * curr[part].m * curr[k].m;
        fact = mg / len_3;
        f_part_k[X] *= fact;
        f_part_k[Y] *= fact;
        f_part_k[Z] *= fact;
        /* Add force in to total forces */
        forces[part][X] += f_part_k[X];
        forces[part][Y] += f_part_k[Y];
        forces[part][Z] += f_part_k[Z];
        forces[k][X] -= f_part_k[X];
        forces[k][Y] -= f_part_k[Y];
        forces[k][Z] -= f_part_k[Z];
    }
}
void Update_part(int part, vect_t forces[], struct particle_s curr[], int n, double delta_t)
{
    double fact = delta_t / curr[part].m;
    curr[part].s[X] += delta_t * curr[part].v[X];
    curr[part].s[Y] += delta_t * curr[part].v[Y];
    curr[part].s[Z] += delta_t * curr[part].v[Z];
    curr[part].v[X] += fact * forces[part][X];
    curr[part].v[Y] += fact * forces[part][Y];
    curr[part].v[Z] += fact * forces[part][Z];
}
int main(int argc, char *argv[])
{
    int n = 2;               /* Number of particles        */
    int n_steps = 10000;     /* Number of timesteps        */
    int step;                /* Current step               */
    int part;                /* Current particle           */
    double delta_t = 0.01;   /* Size of timestep           */
    struct particle_s *curr; /* Current state of system    */
    vect_t *forces;          /* Forces on each particle    */
    int thread_count = 8;    /* Number of threads          */
    double start, finish;    /* For timings                */
    vect_t *loc_forces;      /* Forces computed by each thread   */
    curr = malloc(n * sizeof(struct particle_s));
    forces = malloc(n * sizeof(vect_t));
    loc_forces = malloc(thread_count * n * sizeof(vect_t));
    Gen_init_cond(curr, n);
    start = omp_get_wtime();
    Output_state(curr, n); // print initial positions
#pragma omp parallel num_threads(thread_count) default(none) shared(curr, forces, thread_count, delta_t, n, n_steps, loc_forces) private(step, part)
    {
        int my_rank = omp_get_thread_num();
        int thread;
        for (step = 1; step <= n_steps; step++)
        {
// memset(forces, 0, n*sizeof(vect_t));
#pragma omp for
            for (part = 0; part < thread_count * n; part++)
                loc_forces[part][X] = loc_forces[part][Y] = loc_forces[part][Z] = 0.0;
#pragma omp for schedule(static, 1)
            for (part = 0; part < n - 1; part++)
                Compute_force(part, loc_forces + my_rank * n, curr, n);
#pragma omp for
            for (part = 0; part < n; part++)
            {
                forces[part][X] = forces[part][Y] = forces[part][Z] = 0.0;
                for (thread = 0; thread < thread_count; thread++)
                {
                    forces[part][X] += loc_forces[thread * n + part][X];
                    forces[part][Y] += loc_forces[thread * n + part][Y];
                    forces[part][Z] += loc_forces[thread * n + part][Z];
                }
            }
#pragma omp for
            for (part = 0; part < n; part++)
                Update_part(part, forces, curr, n, delta_t);
#pragma omp single
            Output_state(curr, n);
        }
    }
    finish = omp_get_wtime();
    printf("Elapsed time = %1.f seconds\n", finish - start);
    free(curr);
    free(forces);
    free(loc_forces);
    return 0;
}
/*
gcc -g -Wall -fopenmp -o ompol2 ompol2.c -lm
srun -n1 --reservation=fri --cpus-per-task=8 ./ompol2
POMEMBNO! DA JE  --cpus-per-task=8 ENAK thread_count
*/
