/* Minimum tool clearance along the joint-linear path used by board_geometry.py.
 * Link records contain xyz, a fixed quaternion (wxyz), axis, sign and offset.
 * sin and cos are supplied by the board's math runtime. */
extern double sin(double);
extern double cos(double);

static void rotate(const double q[4], const double p[3], double out[3])
{
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    const double cx = y*p[2] - z*p[1], cy = z*p[0] - x*p[2], cz = x*p[1] - y*p[0];
    out[0] = p[0] + 2*(w*cx + y*cz - z*cy);
    out[1] = p[1] + 2*(w*cy + z*cx - x*cz);
    out[2] = p[2] + 2*(w*cz + x*cy - y*cx);
}

static void compose(double q[4], const double b[4])
{
    const double w=q[0], x=q[1], y=q[2], z=q[3];
    q[0]=w*b[0]-x*b[1]-y*b[2]-z*b[3];
    q[1]=w*b[1]+x*b[0]+y*b[3]-z*b[2];
    q[2]=w*b[2]-x*b[3]+y*b[0]+z*b[1];
    q[3]=w*b[3]+x*b[2]-y*b[1]+z*b[0];
}

double grasp_min_height(const double *links, int nlinks, const double *points, int npoints,
                        const double *start, const double *goal, int samples)
{
    double lowest = __DBL_MAX__;
    for (int k=0; k<samples; ++k) {
        double rotation[4] = {1, 0, 0, 0};
        double height = 0;
        const double fraction = (double)k / (samples-1);
        for (int i=0; i<nlinks; ++i) {
            const double *link = links + 12*i;
            double shift[3];
            rotate(rotation, link, shift);
            height += shift[2];
            compose(rotation, link + 3);
            if (link[10] != 0) {
                const double angle = start[i] + fraction * (goal[i] - start[i]);
                const double half = (angle * link[10] + link[11]) * 0.5;
                const double s = sin(half);
                const double joint[4] = {cos(half), link[7]*s, link[8]*s, link[9]*s};
                compose(rotation, joint);
            }
        }
        for (int j=0; j<npoints; ++j) {
            double offset[3];
            rotate(rotation, points + 3*j, offset);
            const double z = height + offset[2];
            if (!__builtin_isfinite(z))
                return z;
            if (z < lowest)
                lowest = z;
        }
    }
    return lowest;
}

/* Six-column damped least squares and bounded translation refinement.
 * The caller supplies motor-space step bounds and still checks the swept path. */
int grasp_approach_step(const double columns[6][6], const double signs[6],
                        const double error[6], const double bounds[6][2],
                        double damping, double rotation_weight, double step[6])
{
    double a[6][7], y[6], seed[6], jac[6][6], norm[6];
    double residual[6] = {error[0], error[1], error[2], 0, 0, 0};
    const double ridge = damping * damping;
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            double sum = 0;
            for (int k = 0; k < 6; ++k)
                sum += columns[k][i] * columns[k][j];
            a[i][j] = sum + (i == j ? ridge : 0);
        }
        a[i][6] = error[i];
    }
    for (int i = 0; i < 6; ++i) {
        if (!(a[i][i] > 1e-12))
            return 0;
        for (int j = i + 1; j < 6; ++j) {
            const double ratio = a[j][i] / a[i][i];
            for (int k = i + 1; k <= 6; ++k)
                a[j][k] -= ratio * a[i][k];
        }
    }
    for (int i = 5; i >= 0; --i) {
        double sum = 0;
        for (int j = i + 1; j < 6; ++j)
            sum += a[i][j] * y[j];
        y[i] = (a[i][6] - sum) / a[i][i];
    }
    for (int i = 0; i < 6; ++i) {
        double dq = 0;
        norm[i] = ridge;
        for (int j = 0; j < 6; ++j) {
            dq += columns[i][j] * y[j];
            jac[i][j] = columns[i][j] * signs[i] * (j < 3 ? 1 : rotation_weight);
            norm[i] += jac[i][j] * jac[i][j];
        }
        dq /= signs[i];
        if (!__builtin_isfinite(dq))
            return 0;
        seed[i] = step[i] = dq < bounds[i][0] ? bounds[i][0] : dq > bounds[i][1] ? bounds[i][1] : dq;
        for (int j = 0; j < 3; ++j)
            residual[j] -= jac[i][j] * step[i];
    }
    for (int sweep = 0; sweep < 3; ++sweep) {
        for (int k = 0; k < 6; ++k) {
            const int i = sweep == 1 ? 5 - k : k;
            double gradient = -ridge * (step[i] - seed[i]);
            for (int j = 0; j < 6; ++j)
                gradient += jac[i][j] * residual[j];
            const double next = step[i] + gradient / norm[i];
            if (!__builtin_isfinite(next))
                return 0;
            const double bounded = next < bounds[i][0] ? bounds[i][0] : next > bounds[i][1] ? bounds[i][1] : next;
            const double change = bounded - step[i];
            for (int j = 0; j < 6; ++j)
                residual[j] -= jac[i][j] * change;
            step[i] = bounded;
        }
    }
    return 1;
}
