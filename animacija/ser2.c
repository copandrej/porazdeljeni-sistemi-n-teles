#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define X 0
#define Y 1
#define Z 2

const double G = 9e-10;

typedef double vect_t[3]; /* Vector type for position, etc. */

struct particle_s
{
    double m; /* Mass     */
    vect_t s; /* Position */
    vect_t v; /* Velocity */
};

void Output_state(struct particle_s curr[], int n)
{
    for (int part = 0; part < n; part++)
    {
        printf("%f %14f %14f\n", curr[part].s[X], curr[part].s[Y], curr[part].s[Z]);
    }
}

void Buffered_Output_state(struct particle_s curr[], int n, char *buff)
{
    for (int part = 0; part < n; part++)
    {
        char temp[100];
        sprintf(temp, "%f %f %f ", curr[part].s[X], curr[part].s[Y], curr[part].s[Z]);
        strcat(buff, temp);
    }
    strcat(buff, "\n");
}

int rand_int(int range)
{
    return rand() % range;
}

void Gen_init_cond(struct particle_s curr[], int n)
{
    int part;
    double mass = 2.0e24;
    double gap = 9.0e4;
    double speed = 3.0e1;

    for (part = 0; part < n; part++)
    {
        curr[part].m = mass + rand_int((int)1.0e12);
        int per = part%6;
        int ix = (per-per%2)/2;
        /*printf("%d\n", ix);
        fflush(stdout);*/

        if (per % 2 == 0)
        {   
            curr[part].s[ix] = part *gap/2;
            curr[part].s[(ix+1)%3] = part * -gap/2;
            curr[part].s[(ix+2)%3] = 1.0e5 + part * (2.0e5);
        }
        if (per % 2 == 1)
        {
            curr[part].s[ix] = -(part * gap/2);
            curr[part].s[(ix+1)%3] = -(part *-gap/2);
            curr[part].s[(ix+2)%3] = -(1.0e5 - part * (2.0e5));
        }
        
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

    for (k = 0; k < n; k++)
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
    int n = 200;          /* Number of particles        */
    int n_steps = 5000;   /* Number of timesteps        */
    int step;             /* Current step               */
    int part;             /* Current particle           */
    double delta_t = 0.8; /* Size of timestep           */
    int print_steps = 10; /* k steps before printing, n_steps % print_steps must be 0 */

    struct particle_s *curr; /* Current state of system    */
    vect_t *forces;          /* Forces on each particle    */
    double start, finish;    /* For timings                */

    curr = malloc(n * sizeof(struct particle_s));
    forces = malloc(n * sizeof(vect_t));

    Gen_init_cond(curr, n);
    start = omp_get_wtime();
    // Output_state(curr, n); // print initial positions

    // output
    char *buff = malloc(sizeof(char) * n * 100 * print_steps); // buffered output

    FILE *fp;
    fp = fopen("out.txt", "w+");

    for (step = 0; step <= n_steps; step++) // zamenjal da začne šteti od 0, ker je lažje za buff output
    {
        for (part = 0; part < n; part++)
            Compute_force(part, forces, curr, n);

        for (part = 0; part < n; part++)
            Update_part(part, forces, curr, n, delta_t);

        if (step % print_steps == 0)
        {
            fprintf(fp, "%s", buff);
            buff[0] = 0; // fast buffer clearing
        }

        // Output_state(curr, n);
        Buffered_Output_state(curr, n, buff);
    }

    finish = omp_get_wtime();
    printf("Elapsed time = %f seconds\n", finish - start);

    fclose(fp);
    free(buff);
    free(curr);
    free(forces);
    return 0;
}
/*
gcc -g -Wall -fopenmp -o ser2 ser2.c -lm
srun -n1 --reservation=fri --cpus-per-task=1 ./ser2
*/
