# nlmixr2 templates for the simulated IV-bolus reference models.
# The fitting workflow used the shared event-table inputs and subject splits.

library(nlmixr2)

one_compartment_iv_bolus <- function() {
  ini({
    tcl <- log(4.0)
    tv <- log(20.0)
    eta.cl ~ 0.09
    eta.v ~ 0.0625
    prop.err <- 0.15
  })
  model({
    cl <- exp(tcl + eta.cl)
    v <- exp(tv + eta.v)
    d/dt(central) = -(cl / v) * central
    cp = central / v
    cp ~ prop(prop.err)
  })
}

two_compartment_iv_bolus <- function() {
  ini({
    tcl <- log(4.0)
    tvc <- log(20.0)
    tq <- log(6.0)
    tvp <- log(30.0)
    eta.cl ~ 0.09
    eta.vc ~ 0.0625
    eta.q ~ 0.09
    eta.vp ~ 0.0625
    prop.err <- 0.15
  })
  model({
    cl <- exp(tcl + eta.cl)
    vc <- exp(tvc + eta.vc)
    q <- exp(tq + eta.q)
    vp <- exp(tvp + eta.vp)

    d/dt(central) = -(cl / vc + q / vc) * central + (q / vp) * peripheral
    d/dt(peripheral) = (q / vc) * central - (q / vp) * peripheral

    cp = central / vc
    cp ~ prop(prop.err)
  })
}

three_compartment_iv_bolus <- function() {
  ini({
    tcl <- log(4.0)
    tvc <- log(20.0)
    tq1 <- log(6.0)
    tvp1 <- log(30.0)
    tq2 <- log(4.0)
    tvp2 <- log(25.0)
    eta.cl ~ 0.09
    eta.vc ~ 0.0625
    eta.q1 ~ 0.09
    eta.vp1 ~ 0.0625
    eta.q2 ~ 0.09
    eta.vp2 ~ 0.0625
    prop.err <- 0.15
  })
  model({
    cl <- exp(tcl + eta.cl)
    vc <- exp(tvc + eta.vc)
    q1 <- exp(tq1 + eta.q1)
    vp1 <- exp(tvp1 + eta.vp1)
    q2 <- exp(tq2 + eta.q2)
    vp2 <- exp(tvp2 + eta.vp2)

    d/dt(central) = -(cl / vc + q1 / vc + q2 / vc) * central +
      (q1 / vp1) * peripheral1 + (q2 / vp2) * peripheral2
    d/dt(peripheral1) = (q1 / vc) * central - (q1 / vp1) * peripheral1
    d/dt(peripheral2) = (q2 / vc) * central - (q2 / vp2) * peripheral2

    cp = central / vc
    cp ~ prop(prop.err)
  })
}

fit_focei <- function(model_fun, event_table) {
  nlmixr2(model_fun, event_table, est = "focei")
}
