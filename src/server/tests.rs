use super::{ServeError, bind, runtime};
use std::net::SocketAddr;

fn any_local_port() -> SocketAddr {
    "127.0.0.1:0".parse().unwrap()
}

#[test]
fn bind_names_the_address_it_cannot_take() {
    let taken = std::net::TcpListener::bind(any_local_port()).unwrap();
    let addr = taken.local_addr().unwrap();
    let err = runtime().unwrap().block_on(bind(addr)).unwrap_err();
    assert!(matches!(err, ServeError::Bind { addr: a, .. } if a == addr));
    assert!(err.to_string().contains(&addr.to_string()), "{err}");
}
