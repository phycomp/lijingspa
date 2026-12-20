from linepay import LinePay

line_pay = LinePay(
    channel_id=os.getenv('LINE_PAY_CHANNEL_ID'),
    channel_secret=os.getenv('LINE_PAY_SECRET'),
    sandbox=True
)

def 付款(order):
    response = line_pay.request(
        amount=order['amount'],
        currency='TWD',
        order_id=order['id'],
        packages=[{
            "id": "pkg1",
            "amount": order['amount'],
            "name": "商品订单",
            "products": [{
                "name": order['product_name'],
                "quantity": 1,
                "price": order['amount']
            }]
        }],
        redirect_urls={
            "confirm_url": "https://your-domain.com/confirm",
            "cancel_url": "https://your-domain.com/cancel"
        }
    )
    return response.info.paymentUrl.transactionId, response.info.paymentUrl.web

def 確認(transaction_id):
    response = line_pay.confirm(transaction_id)
    if response.returnCode == '0000':
        # 更新订单状态
        update_order_status(transaction_id, 'paid')
        return True
    return False
