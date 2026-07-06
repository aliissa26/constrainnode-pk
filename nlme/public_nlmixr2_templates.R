# Candidate nlmixr2 templates for the public IV-bolus cohorts.
# Structure selection used training and validation subjects only.

library(nlmixr2)

public_one_compartment <- function() {
  ini({
    tcl <- log(5.0)
    tv <- log(25.0)
    eta.cl ~ 0.10
    eta.v ~ 0.10
    prop.err <- 0.20
  })
  model({
    cl <- exp(tcl + eta.cl)
    v <- exp(tv + eta.v)
    d/dt(central) = -(cl / v) * central
    cp = central / v
    cp ~ prop(prop.err)
  })
}

public_two_compartment <- function() {
  ini({
    tcl <- log(5.0)
    tvc <- log(25.0)
    tq <- log(3.0)
    tvp <- log(30.0)
    eta.cl ~ 0.10
    eta.vc ~ 0.10
    eta.q ~ 0.10
    eta.vp ~ 0.10
    prop.err <- 0.20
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

public_three_compartment <- function() {
  ini({
    tcl <- log(5.0)
    tvc <- log(25.0)
    tq1 <- log(3.0)
    tvp1 <- log(30.0)
    tq2 <- log(2.0)
    tvp2 <- log(40.0)
    eta.cl ~ 0.10
    eta.vc ~ 0.10
    eta.q1 ~ 0.10
    eta.vp1 ~ 0.10
    eta.q2 ~ 0.10
    eta.vp2 ~ 0.10
    prop.err <- 0.20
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

public_candidate_models <- list(
  one_compartment = public_one_compartment,
  two_compartment = public_two_compartment,
  three_compartment = public_three_compartment
)

fit_public_candidates <- function(event_table) {
  lapply(public_candidate_models, function(model_fun) {
    nlmixr2(model_fun, event_table, est = "focei")
  })
}
