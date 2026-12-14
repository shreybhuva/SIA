class WorkOrder {
  final String id;
  final String address;
  final String faultCode; // e.g. LOS-02 (loss of signal), ONT-11
  final String serviceType; // FTTH, FTTB
  String status;
  final List<String> photoPaths;
  String notes;

  WorkOrder({required this.id, required this.address, required this.faultCode, required this.serviceType,
      this.status = 'assigned', List<String>? photoPaths, this.notes = ''})
      : photoPaths = photoPaths ?? [];

  factory WorkOrder.fromJson(Map<String, dynamic> j) => WorkOrder(
      id: j['id'], address: j['address'], faultCode: j['fault_code'], serviceType: j['service_type'],
      status: j['status'] ?? 'assigned');

  Map<String, dynamic> toJson() => {
        'id': id, 'status': status, 'notes': notes, 'photos': photoPaths,
      };
}
